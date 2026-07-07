"""
=============================================================================
  VEGETATION END-OF-SEASON (EOS) DETECTION — RANDOM FOREST PIPELINE
=============================================================================
  Full workflow:
    STEP 1  — Generate EOS labels for every year using the threshold algorithm
    STEP 2  — Assemble training dataset (X = raw NDVI, y = EOS month)
    STEP 3  — Train Random Forest classifier
    STEP 4  — Evaluate: accuracy, confusion matrix, classification report,
                         feature importance
    STEP 5  — Inference on a new year  →  predicted EOS raster

  EOS algorithm (per pixel):
    1. Smooth the 12-month NDVI time-series with a Savitzky-Golay filter.
    2. Compute a dynamic threshold = min + 20 % of seasonal amplitude.
    3. Locate the NDVI peak month.
    4. After the peak, find the first month where:
         (a) smoothed NDVI < threshold   (senescence phase)
         (b) NDVI trend is decreasing    (diff < 0)
       That is the EOS month.

  Key difference from SOS:
    SOS searches BEFORE the peak for the first upward crossing.
    EOS searches AFTER the peak for the first downward crossing.

  Void / NaN fix (see comment in STEP 1):
    A pixel is kept valid as long as at least MIN_VALID_MONTHS months
    have good data.  Missing months are filled by linear interpolation
    along the time axis before smoothing, which preserves the seasonal
    shape far better than a flat median fill.
=============================================================================
"""

import os
import numpy as np
import rasterio as rio
from scipy.signal import savgol_filter

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt
import joblib   # to save / load the trained model


# =============================================================================
#  CONFIGURATION  —  edit these paths to match your setup
# =============================================================================

BASE_PATH   = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data"

TRAIN_YEARS = [2017, 2018, 2019, 2021, 2023]   # years used for training
INFER_YEAR  = 2025                              # year to predict

MODEL_PATH  = os.path.join(BASE_PATH, "eos_rf_model.joblib")
METRICS_DIR = os.path.join(BASE_PATH, "metrics_eos")
os.makedirs(METRICS_DIR, exist_ok=True)

# Savitzky-Golay parameters (must stay the same in STEP 1 and STEP 5)
SG_WINDOW   = 5
SG_POLYORD  = 2

# Minimum number of valid (non-NaN) months a pixel must have to be processed.
# Pixels with fewer valid months than this are masked out (EOS = 0).
# Set to 12 to replicate the original strict behaviour (any gap = invalid).
MIN_VALID_MONTHS = 8

# Random Forest parameters
N_TREES     = 200
MAX_SAMPLES = 500_000   # cap pixels per year to avoid memory issues
RANDOM_SEED = 42


# =============================================================================
#  HELPER FUNCTIONS
# =============================================================================

def stacked_path(year: int) -> str:
    return os.path.join(BASE_PATH, f"{year}_stacked.tif")

def eos_path(year: int) -> str:
    return stacked_path(year).replace(".tif", "_EOS_savgol2.tif")


def fill_temporal_gaps(arr: np.ndarray, nan_mask: np.ndarray) -> np.ndarray:
    """
    Fill missing months by linear interpolation along the time axis (axis 2).

    This preserves the seasonal shape far better than a flat median fill,
    which is important for the diff > 0 / diff < 0 trend tests used in the
    EOS (and SOS) algorithm.

    Parameters
    ----------
    arr      : ndarray  (rows, cols, 12)  — raw NDVI, may contain NaNs
    nan_mask : ndarray  (rows, cols, 12)  — True where arr is NaN

    Returns
    -------
    out : ndarray  (rows, cols, 12)
        Same as arr but with partial gaps filled by interpolation.
        Pixels that are entirely NaN across all 12 months are left as NaN.
    """
    rows, cols, months = arr.shape
    x = np.arange(months, dtype=float)

    flat      = arr.reshape(-1, months)
    flat_mask = nan_mask.reshape(-1, months)

    # Only process pixels that have SOME valid months but not all
    partial_gap = flat_mask.any(axis=1) & ~flat_mask.all(axis=1)

    out = flat.copy()
    for i in np.where(partial_gap)[0]:
        y, m = flat[i], flat_mask[i]
        out[i, m] = np.interp(x[m], x[~m], y[~m])

    return out.reshape(rows, cols, months)


def compute_eos(arr_filled: np.ndarray) -> np.ndarray:
    """
    Apply the Savitzky-Golay + threshold-crossing EOS algorithm.

    Parameters
    ----------
    arr_filled : ndarray  (rows, cols, 12)
        NDVI time-series with NaNs already filled by interpolation.

    Returns
    -------
    eos : ndarray  (rows, cols)  uint8
        Month number 1-12 of first detected EOS after the seasonal peak.
        0 = not detected.

    Algorithm
    ---------
    1. Smooth with Savitzky-Golay.
    2. Dynamic threshold = min + 20 % × amplitude  (same as SOS).
    3. Find the peak month (argmax of smoothed NDVI).
    4. Build a boolean mask that is True only for months AFTER the peak.
    5. EOS condition: smoothed < threshold  AND  diff < 0  AND  post-peak.
    6. Take the first True along the time axis.
    """
    # --- smooth ---
    smoothed = savgol_filter(arr_filled, window_length=SG_WINDOW,
                             polyorder=SG_POLYORD, axis=2)

    # --- per-pixel dynamic threshold: min + 20 % of amplitude ---
    ndvi_min = np.min(smoothed, axis=2)
    ndvi_max = np.max(smoothed, axis=2)
    threshold = (ndvi_min + 0.2 * (ndvi_max - ndvi_min))[:, :, np.newaxis]

    # --- decreasing trend ---
    diff = np.diff(smoothed, axis=2)
    # pad to keep shape (12): repeat the last difference in the last slot
    diff = np.concatenate([diff, diff[:, :, -1:]], axis=2)

    # --- post-peak mask ---
    # peak_month shape: (rows, cols), 0-based index
    peak_month = np.argmax(smoothed, axis=2)
    # broadcast month indices against the peak to build a post-peak boolean mask
    month_idx   = np.arange(12)[np.newaxis, np.newaxis, :]     # (1, 1, 12)
    post_peak   = month_idx > peak_month[:, :, np.newaxis]      # (rows, cols, 12)

    # --- combine all three conditions ---
    condition = (smoothed < threshold) & (diff < 0) & post_peak

    # argmax on a boolean array returns the index of the first True (0-based)
    # → add 1 to convert to 1-based month number
    # If no True exists, argmax returns 0; we overwrite those with 0 below.
    eos = np.argmax(condition, axis=2).astype(np.uint8) + 1
    eos[~np.any(condition, axis=2)] = 0   # no valid EOS found

    return eos


# =============================================================================
#  STEP 1 — GENERATE EOS LABEL RASTERS FOR EVERY TRAINING YEAR
# =============================================================================
#
#  NaN / void handling (FIX applied here):
#
#  Original SOS code used:
#      sos[nan_mask.any(axis=2)] = 0
#  This is a union of all monthly void masks, so one bad month contaminates
#  the entire pixel for the year — the label raster ends up shaped like the
#  worst available image.
#
#  Fix:
#  1. Fill partial gaps by LINEAR INTERPOLATION along the time axis instead
#     of a flat median, so the seasonal shape used by the algorithm is not
#     distorted at the gap edges.
#  2. Only invalidate pixels that have FEWER than MIN_VALID_MONTHS clean
#     months, rather than any gap at all.
# =============================================================================

print("\n" + "="*60)
print("STEP 1 — Generating EOS label rasters")
print("="*60)

for year in TRAIN_YEARS:
    sp = stacked_path(year)
    op = eos_path(year)

    if os.path.exists(op):
        print(f"  {year}: already exists, skipping.")
        continue

    if not os.path.exists(sp):
        print(f"  {year}: stacked file NOT FOUND — skipping: {sp}")
        continue

    with rio.open(sp) as ds:
        arr  = ds.read()          # (12, rows, cols)
        meta = ds.meta.copy()

    arr      = np.moveaxis(arr, 0, -1)   # → (rows, cols, 12)
    nan_mask = np.isnan(arr)

    # Count valid months per pixel
    n_valid = (~nan_mask).sum(axis=2)    # (rows, cols)

    # Fill gaps by interpolation (linear along time axis)
    arr_filled = fill_temporal_gaps(arr, nan_mask)

    # Remaining NaNs (pixels that are ALL NaN) → flat median fallback
    still_nan = np.isnan(arr_filled)
    if still_nan.any():
        arr_filled = np.where(
            still_nan,
            np.nanmedian(arr_filled, axis=2, keepdims=True),
            arr_filled
        )

    eos = compute_eos(arr_filled)

    # Mask out pixels with too few valid months
    eos[n_valid < MIN_VALID_MONTHS] = 0

    meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
    with rio.open(op, "w", **meta) as dst:
        dst.write(eos, 1)

    valid_pct = 100 * np.sum(eos > 0) / eos.size
    print(f"  {year}: saved  ({valid_pct:.1f}% valid pixels)")


# =============================================================================
#  STEP 2 — ASSEMBLE TRAINING DATASET
#
#  X  (features)  : raw NDVI values, one row per pixel  →  shape (N, 12)
#  y  (labels)    : EOS month 1-12                      →  shape (N,)
#
#  We use the RAW NDVI (not smoothed) as features so the model can
#  generalise from messy real-world signals.  The smoothing was only
#  needed by the rule-based algorithm to produce clean labels.
#
#  Pixel validity here mirrors STEP 1: keep pixels where EOS was detected
#  AND at least MIN_VALID_MONTHS months are non-NaN in the raw stack.
# =============================================================================

print("\n" + "="*60)
print("STEP 2 — Assembling training dataset")
print("="*60)

X_list, y_list = [], []

for year in TRAIN_YEARS:
    sp = stacked_path(year)
    op = eos_path(year)

    if not os.path.exists(sp) or not os.path.exists(op):
        print(f"  {year}: missing file(s), skipping.")
        continue

    with rio.open(sp) as ds:
        arr = ds.read()           # (12, rows, cols)
    with rio.open(op) as ds:
        eos = ds.read(1)          # (rows, cols)

    # Flatten to pixel rows: each pixel becomes a sample of 12 features
    X = arr.reshape(12, -1).T    # (rows*cols, 12)
    y = eos.reshape(-1)          # (rows*cols,)

    # Keep only pixels where EOS was successfully detected
    valid = y > 0
    # Mirror the MIN_VALID_MONTHS criterion used in STEP 1
    n_valid_flat = (~np.isnan(X)).sum(axis=1)
    valid = valid & (n_valid_flat >= MIN_VALID_MONTHS)

    X_valid = X[valid]
    y_valid = y[valid]

    # Sub-sample if too many pixels (saves memory and speeds up training)
    if len(y_valid) > MAX_SAMPLES:
        idx = np.random.default_rng(RANDOM_SEED).choice(
            len(y_valid), MAX_SAMPLES, replace=False)
        X_valid = X_valid[idx]
        y_valid = y_valid[idx]

    # For the RF we fill the remaining NaN gaps in X with the pixel median
    # (safe here because MIN_VALID_MONTHS guarantees enough real values)
    nan_in_X = np.isnan(X_valid)
    if nan_in_X.any():
        row_medians = np.nanmedian(X_valid, axis=1, keepdims=True)
        X_valid = np.where(nan_in_X, row_medians, X_valid)

    X_list.append(X_valid)
    y_list.append(y_valid)
    print(f"  {year}: {len(y_valid):,} samples added")

X_all = np.vstack(X_list)
y_all = np.concatenate(y_list)

print(f"\n  Total training samples : {X_all.shape[0]:,}")
print(f"  Feature shape          : {X_all.shape}")
print(f"  EOS months present     : {np.unique(y_all)}")

# Month names for readable plots later
MONTH_NAMES   = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]
FEATURE_NAMES = [f"NDVI_{m}" for m in MONTH_NAMES]
CLASSES       = sorted(np.unique(y_all))
CLASS_LABELS  = [MONTH_NAMES[c-1] for c in CLASSES]


# =============================================================================
#  STEP 3 — TRAIN RANDOM FOREST
# =============================================================================

print("\n" + "="*60)
print("STEP 3 — Training Random Forest")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=y_all      # keep class proportions equal in train & test
)

print(f"  Train samples : {len(y_train):,}")
print(f"  Test  samples : {len(y_test):,}")

rf = RandomForestClassifier(
    n_estimators=N_TREES,
    max_depth=None,          # grow full trees — RF is robust to overfitting
    min_samples_leaf=5,      # at least 5 pixels needed to form a leaf
    class_weight="balanced", # compensate if some months are rarer than others
    n_jobs=-1,               # use all CPU cores
    random_state=RANDOM_SEED,
)

rf.fit(X_train, y_train)
print("  Training complete.")

# Save model so you don't need to retrain every time
joblib.dump(rf, MODEL_PATH)
print(f"  Model saved to: {MODEL_PATH}")


# =============================================================================
#  STEP 4 — EVALUATION METRICS
#
#  Below each metric is explained in plain language with a concrete example.
# =============================================================================

print("\n" + "="*60)
print("STEP 4 — Evaluation metrics")
print("="*60)

y_pred = rf.predict(X_test)


# ------------------------------------------------------------
#  4-A  OVERALL ACCURACY
#
#  What it is:
#    The fraction of test pixels where the predicted EOS month
#    exactly matches the true EOS month.
#
#  Example:
#    100 pixels tested; model is right on 82 → accuracy = 0.82 (82%)
#
#  Weakness:
#    If 90 % of pixels have EOS in October and you always predict
#    October, you get 90 % accuracy while being useless for every
#    other month.  That is why balanced accuracy exists.
# ------------------------------------------------------------
acc = accuracy_score(y_test, y_pred)
print(f"\n  Overall accuracy     : {acc:.4f}  ({acc*100:.1f}%)")


# ------------------------------------------------------------
#  4-B  BALANCED ACCURACY
#
#  What it is:
#    Accuracy computed separately per class, then averaged.
#    A class with only 50 pixels counts as much as one with 50,000.
#
#  Example:
#    Month 9: 95% correct.  Month 11: 60% correct.
#    Balanced accuracy = (0.95 + 0.60) / 2 = 0.775
#
#    This is lower than plain accuracy when common classes are easy
#    and rare classes are hard — which is almost always the case.
# ------------------------------------------------------------
bal_acc = balanced_accuracy_score(y_test, y_pred)
print(f"  Balanced accuracy    : {bal_acc:.4f}  ({bal_acc*100:.1f}%)")


# ------------------------------------------------------------
#  4-C  CLASSIFICATION REPORT  (per-class metrics)
#
#  Precision — of all pixels predicted as Month X,
#              what fraction truly are Month X?
#    "When I say October, how often am I right?"
#    Example: predicted Oct 200 times; 160 correct → Precision = 0.80
#
#  Recall    — of all true Month X pixels,
#              what fraction did I correctly predict as Month X?
#    "Of all real October pixels, how many did I catch?"
#    Example: 250 real Oct pixels; found 160 → Recall = 0.64
#
#  F1-score  — harmonic mean of precision and recall.
#    Balances both.  F1 = 2 × (P × R) / (P + R)
#    Example: F1 = 2 × (0.80 × 0.64) / (0.80 + 0.64) = 0.71
#
#  Support   — number of TRUE pixels in that class in the test set.
#    Tells you how reliable each row's metrics are.
# ------------------------------------------------------------
print("\n  Per-class metrics (Precision / Recall / F1):\n")
report = classification_report(
    y_test, y_pred,
    labels=CLASSES,
    target_names=CLASS_LABELS,
    zero_division=0
)
print(report)


# ------------------------------------------------------------
#  4-D  CONFUSION MATRIX
#
#  What it is:
#    A grid where rows = true month, columns = predicted month.
#    Cell (i, j) = how many pixels with TRUE month i were
#                  PREDICTED as month j.
#    Perfect model: all values on the diagonal, zeros elsewhere.
#
#  Example (3-class snippet):
#              Pred Sep  Pred Oct  Pred Nov
#   True Sep [   85       12         3   ]   ← 85 correct, 12 misread as Oct
#   True Oct [    8       210        7   ]   ← 210 correct
#   True Nov [    2        9        95   ]   ← 95 correct
#
#  Useful insight: off-diagonal clusters tell you WHICH months
#  are confused with each other (e.g. October ↔ November).
# ------------------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=CLASS_LABELS)
disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=45)
ax.set_title("Confusion matrix — EOS month prediction\n"
             "(rows = true, columns = predicted; diagonal = correct)")
plt.tight_layout()
cm_path = os.path.join(METRICS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.show()
print(f"\n  Confusion matrix saved → {cm_path}")


# ------------------------------------------------------------
#  4-E  FEATURE IMPORTANCE
#
#  What it is:
#    For each of the 12 input months (features), how much did
#    that month's NDVI value contribute to the model's decisions?
#    Values sum to 1.0.
#
#  Example:
#    October importance = 0.25 → the October NDVI is the single
#    most informative feature; November = 0.18 is second.
#    January = 0.01 → almost useless for predicting EOS.
#
#  This tells you WHICH months carry the most signal, useful
#  for future feature engineering or data collection decisions.
# ------------------------------------------------------------

importances = rf.feature_importances_
order = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(12), importances[order],
       color=plt.cm.RdYlGn(importances[order] / importances.max()))
ax.set_xticks(range(12))
ax.set_xticklabels([FEATURE_NAMES[i] for i in order], rotation=45, ha="right")
ax.set_ylabel("Importance (sum = 1.0)")
ax.set_title("Feature importance — which month NDVI matters most for EOS?")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fi_path = os.path.join(METRICS_DIR, "feature_importance.png")
plt.savefig(fi_path, dpi=150)
plt.show()
print(f"  Feature importance plot saved → {fi_path}")


# ------------------------------------------------------------
#  4-F  ERROR DISTANCE  (month-level offset)
#
#  What it is:
#    For each test pixel, compute |predicted_month - true_month|.
#    This is more informative than accuracy alone because it
#    shows HOW WRONG the errors are.
#
#  Example:
#    Accuracy = 80 % sounds ok, but if the remaining 20 % are all
#    off by only 1 month, the model is practically very useful.
#    If they are off by 5+ months, you have a real problem.
# ------------------------------------------------------------

errors = np.abs(y_pred.astype(int) - y_test.astype(int))
print(f"\n  Error distance (|predicted - true| in months):")
print(f"    Exact match  (0 months off) : {(errors==0).mean()*100:.1f}%")
print(f"    Within ±1 month             : {(errors<=1).mean()*100:.1f}%")
print(f"    Within ±2 months            : {(errors<=2).mean()*100:.1f}%")
print(f"    Mean absolute error         : {errors.mean():.2f} months")
print(f"    Median absolute error       : {np.median(errors):.1f} months")

fig, ax = plt.subplots(figsize=(8, 4))
unique_errs, counts = np.unique(errors, return_counts=True)
ax.bar(unique_errs, counts / counts.sum() * 100,
       color="#4C9BE8", edgecolor="white")
ax.set_xlabel("Month offset (|predicted − true|)")
ax.set_ylabel("% of test pixels")
ax.set_title("Prediction error distribution\n"
             "bar at 0 = exact match; bar at 1 = off by one month")
ax.set_xticks(unique_errs)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
err_path = os.path.join(METRICS_DIR, "error_distribution.png")
plt.savefig(err_path, dpi=150)
plt.show()
print(f"  Error distribution plot saved → {err_path}")


# =============================================================================
#  STEP 5 — INFERENCE ON A NEW YEAR
# =============================================================================

print("\n" + "="*60)
print(f"STEP 5 — Inference on {INFER_YEAR}")
print("="*60)

infer_stacked = stacked_path(INFER_YEAR)

if not os.path.exists(infer_stacked):
    print(f"  File not found: {infer_stacked}")
    print("  Skipping inference.")
else:
    # Load model (useful if you re-run only this block later)
    rf_loaded = joblib.load(MODEL_PATH)

    with rio.open(infer_stacked) as ds:
        arr_infer = ds.read()         # (12, rows, cols)
        meta_infer = ds.meta.copy()
        nrows, ncols = ds.height, ds.width

    arr_infer_t  = np.moveaxis(arr_infer, 0, -1)     # (rows, cols, 12)
    nan_mask_inf = np.isnan(arr_infer_t)
    n_valid_inf  = (~nan_mask_inf).sum(axis=2)        # (rows, cols)

    # Fill gaps by linear interpolation (same as STEP 1)
    arr_infer_filled = fill_temporal_gaps(arr_infer_t, nan_mask_inf)

    # Fallback for all-NaN pixels
    still_nan = np.isnan(arr_infer_filled)
    if still_nan.any():
        arr_infer_filled = np.where(
            still_nan,
            np.nanmedian(arr_infer_filled, axis=2, keepdims=True),
            arr_infer_filled
        )

    # --- flatten to pixel rows ---
    X_infer = arr_infer_filled.reshape(-1, 12)         # (rows*cols, 12)

    # --- valid pixels: same MIN_VALID_MONTHS criterion as training ---
    valid_infer = (n_valid_inf >= MIN_VALID_MONTHS).reshape(-1)

    # Fill any residual NaNs in the feature matrix with row medians
    nan_in_X_inf = np.isnan(X_infer)
    if nan_in_X_inf.any():
        row_medians_inf = np.nanmedian(X_infer, axis=1, keepdims=True)
        X_infer = np.where(nan_in_X_inf, row_medians_inf, X_infer)

    # --- predict only on valid pixels ---
    y_infer = np.zeros(nrows * ncols, dtype=np.uint8)
    y_infer[valid_infer] = rf_loaded.predict(X_infer[valid_infer])

    # --- reshape back to raster ---
    eos_predicted = y_infer.reshape(nrows, ncols)

    # --- save output raster ---
    meta_infer.update({"count": 1, "dtype": "uint8", "nodata": 0})
    out_path = stacked_path(INFER_YEAR).replace(".tif", "_EOS_predicted.tif")
    with rio.open(out_path, "w", **meta_infer) as dst:
        dst.write(eos_predicted, 1)

    valid_pct = 100 * np.sum(eos_predicted > 0) / eos_predicted.size
    print(f"  Predicted EOS raster saved → {out_path}")
    print(f"  Valid pixels: {valid_pct:.1f}%")
    print(f"  EOS month distribution:")
    for m in range(1, 13):
        cnt = np.sum(eos_predicted == m)
        if cnt > 0:
            print(f"    {MONTH_NAMES[m-1]:>3} : {cnt:>8,} pixels  "
                  f"({100*cnt/eos_predicted.size:.1f}%)")

    # --- quick visual check ---
    # Use a reversed colormap: green-to-red reads naturally as
    # "still green in summer → senescent in autumn"
    cmap = plt.cm.get_cmap("RdYlGn_r", 12)
    cmap.set_under("lightgrey")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Compare algorithmic EOS (if it already exists) vs RF prediction
    algo_path = eos_path(INFER_YEAR)
    if os.path.exists(algo_path):
        with rio.open(algo_path) as ds:
            eos_algo = ds.read(1).astype(float)
        eos_algo[eos_algo == 0] = np.nan
        im0 = axes[0].imshow(eos_algo, cmap=cmap, vmin=1, vmax=12)
        axes[0].set_title(f"{INFER_YEAR} — Algorithmic EOS")
        plt.colorbar(im0, ax=axes[0], ticks=range(1, 13), label="EOS month")
    else:
        axes[0].set_visible(False)

    eos_pred_plot = eos_predicted.astype(float)
    eos_pred_plot[eos_pred_plot == 0] = np.nan
    im1 = axes[1].imshow(eos_pred_plot, cmap=cmap, vmin=1, vmax=12)
    axes[1].set_title(f"{INFER_YEAR} — RF Predicted EOS")
    plt.colorbar(im1, ax=axes[1], ticks=range(1, 13), label="EOS month")

    plt.tight_layout()
    map_path = os.path.join(METRICS_DIR, f"{INFER_YEAR}_EOS_comparison.png")
    plt.savefig(map_path, dpi=150)
    plt.show()
    print(f"  Comparison map saved → {map_path}")


print("\n" + "="*60)
print("ALL STEPS COMPLETE")
print("="*60)
