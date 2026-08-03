"""
=============================================================================
  VEGETATION END-OF-SEASON (EOS) DETECTION — TRAINING PIPELINE
  (NDVI + EVI combined)
=============================================================================
  This is the TRAINING script only. For inference on a new year, run
  4_eos_rf_infer.py instead (it loads the model saved here).

  Full workflow:
    STEP 1   — Generate EOS labels for every year using the threshold algorithm
    STEP 1.5 — Diagnostic plot: 6 random pixels, showing raw+smoothed NDVI/EVI,
               thresholds, and the algorithmic EOS BEFORE any RF training
    STEP 2   — Assemble training dataset (X = raw NDVI + EVI, y = EOS month)
    STEP 3   — Train Random Forest classifier, save model to MODEL_PATH
    STEP 4   — Evaluate: accuracy, confusion matrix, classification report,
                          feature importance, error distribution

  EOS algorithm (per pixel):
    1. Smooth the 12-month NDVI AND EVI time-series with a Savitzky-Golay filter.
    2. Compute a dynamic threshold per index = min + 20 % of seasonal amplitude.
    3. Locate the peak month using NDVI (used as the reference index for
       defining "post-peak", since it is the more standard phenology metric).
    4. After the peak, find the first month where BOTH:
         (a) smoothed NDVI < its threshold  AND  smoothed EVI < its threshold
         (b) NDVI trend is decreasing  AND  EVI trend is decreasing
       That is the EOS month. Requiring both indices to agree reduces false
       EOS detections caused by noise in a single index.

  Key difference from SOS:
    SOS searches BEFORE the peak for the first upward crossing.
    EOS searches AFTER the peak for the first downward crossing.

  Void / NaN fix (see comment in STEP 1):
    A pixel is kept valid as long as at least MIN_VALID_MONTHS months
    have good data IN BOTH NDVI AND EVI.  Missing months are filled by
    linear interpolation along the time axis before smoothing, which
    preserves the seasonal shape far better than a flat median fill.

  ASSUMPTION: "{year}_stacked.tif" files must have 24 bands:
    bands 1-12  = monthly NDVI (Jan-Dec)
    bands 13-24 = monthly EVI  (Jan-Dec)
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

BASE_PATH   = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data_evi"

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

# Month names, used throughout (labels, plots)
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

# Diagnostic plot settings (STEP 1.5 - sanity check before training)
DIAG_YEAR    = TRAIN_YEARS[0]   # which year to visualise
DIAG_N_PIXELS = 6
DIAG_SEED    = RANDOM_SEED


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


def compute_eos_detailed(ndvi_filled: np.ndarray, evi_filled: np.ndarray):
    """
    Same as compute_eos, but also returns the intermediate smoothed curves,
    thresholds, and peak month — used by the diagnostic plotting function
    so it can show exactly what the algorithm saw, without recomputing
    the smoothing/threshold logic a second time.

    Returns
    -------
    eos : ndarray (rows, cols) uint8
    details : dict with keys
        smoothed_ndvi, smoothed_evi   : ndarray (rows, cols, 12)
        threshold_ndvi, threshold_evi : ndarray (rows, cols, 1)
        peak_month                    : ndarray (rows, cols)  0-based
    """
    def _smoothed_threshold_diff(arr_filled):
        smoothed = savgol_filter(arr_filled, window_length=SG_WINDOW,
                                 polyorder=SG_POLYORD, axis=2)
        vmin = np.min(smoothed, axis=2)
        vmax = np.max(smoothed, axis=2)
        threshold = (vmin + 0.2 * (vmax - vmin))[:, :, np.newaxis]
        diff = np.diff(smoothed, axis=2)
        diff = np.concatenate([diff, diff[:, :, -1:]], axis=2)
        return smoothed, threshold, diff

    smoothed_ndvi, threshold_ndvi, diff_ndvi = _smoothed_threshold_diff(ndvi_filled)
    smoothed_evi, threshold_evi, diff_evi = _smoothed_threshold_diff(evi_filled)

    # --- post-peak mask, using NDVI as the reference index for the peak ---
    peak_month = np.argmax(smoothed_ndvi, axis=2)
    month_idx = np.arange(12)[np.newaxis, np.newaxis, :]     # (1, 1, 12)
    post_peak = month_idx > peak_month[:, :, np.newaxis]      # (rows, cols, 12)

    # --- combine conditions: both indices must agree ---
    condition_ndvi = (smoothed_ndvi < threshold_ndvi) & (diff_ndvi < 0)
    condition_evi = (smoothed_evi < threshold_evi) & (diff_evi < 0)
    condition = condition_ndvi & condition_evi & post_peak

    eos = np.argmax(condition, axis=2).astype(np.uint8) + 1
    eos[~np.any(condition, axis=2)] = 0

    details = dict(
        smoothed_ndvi=smoothed_ndvi, smoothed_evi=smoothed_evi,
        threshold_ndvi=threshold_ndvi, threshold_evi=threshold_evi,
        peak_month=peak_month,
    )
    return eos, details


def compute_eos(ndvi_filled: np.ndarray, evi_filled: np.ndarray) -> np.ndarray:
    """
    Apply the Savitzky-Golay + threshold-crossing EOS algorithm, requiring
    NDVI AND EVI to agree on the senescence month.

    Parameters
    ----------
    ndvi_filled, evi_filled : ndarray  (rows, cols, 12)
        NDVI / EVI time-series with NaNs already filled by interpolation.

    Returns
    -------
    eos : ndarray  (rows, cols)  uint8
        Month number 1-12 of first detected EOS after the seasonal peak.
        0 = not detected.

    Algorithm
    ---------
    1. Smooth both indices with Savitzky-Golay.
    2. Dynamic threshold per index = min + 20 % × amplitude.
    3. Find the peak month from NDVI (reference index for post-peak timing).
    4. Build a boolean mask that is True only for months AFTER the peak.
    5. EOS condition: (NDVI < its threshold AND EVI < its threshold)
       AND (NDVI diff < 0 AND EVI diff < 0) AND post-peak.
    6. Take the first True along the time axis.
    """
    eos, _ = compute_eos_detailed(ndvi_filled, evi_filled)
    return eos


def load_and_prepare_year(year: int):
    """
    Load a year's stacked NDVI+EVI GeoTIFF, split into the two indices,
    fill temporal gaps, and return everything needed by both STEP 1
    (label generation) and the diagnostic plotting function - so both
    consumers use identical preprocessing.

    Returns
    -------
    ndvi_arr, evi_arr       : ndarray (rows, cols, 12)  raw values, may contain NaN
    ndvi_filled, evi_filled : ndarray (rows, cols, 12)  gap-filled
    n_valid_ndvi, n_valid_evi : ndarray (rows, cols)  count of valid months
    meta : rasterio profile dict (from the source file)
    """
    sp = stacked_path(year)
    with rio.open(sp) as ds:
        arr = ds.read()          # (24, rows, cols): 12 NDVI + 12 EVI
        meta = ds.meta.copy()

    ndvi_arr = np.moveaxis(arr[:12], 0, -1)     # (rows, cols, 12)
    evi_arr  = np.moveaxis(arr[12:24], 0, -1)   # (rows, cols, 12)

    # EVI's denominator (NIR + 6*Red - 7.5*Blue + 1) can get very close to
    # zero for some pixels (dark water, shadow, cloud edges), producing
    # +-inf or absurdly large values. These break the linear algebra
    # savgol_filter relies on internally (LAPACK lstsq), even if only one
    # value in the 12-month window is affected. Treat +-inf and physically
    # implausible magnitudes as missing data (NaN), to be filled the same
    # way as a cloud-masked gap.
    evi_arr = np.where(np.isinf(evi_arr) | (np.abs(evi_arr) > 3), np.nan, evi_arr)

    nan_mask_ndvi = np.isnan(ndvi_arr)
    nan_mask_evi  = np.isnan(evi_arr)

    n_valid_ndvi = (~nan_mask_ndvi).sum(axis=2)    # (rows, cols)
    n_valid_evi  = (~nan_mask_evi).sum(axis=2)     # (rows, cols)

    ndvi_filled = fill_temporal_gaps(ndvi_arr, nan_mask_ndvi)
    evi_filled  = fill_temporal_gaps(evi_arr, nan_mask_evi)

    still_nan_ndvi = np.isnan(ndvi_filled)
    if still_nan_ndvi.any():
        ndvi_filled = np.where(
            still_nan_ndvi,
            np.nanmedian(ndvi_filled, axis=2, keepdims=True),
            ndvi_filled
        )
    still_nan_evi = np.isnan(evi_filled)
    if still_nan_evi.any():
        evi_filled = np.where(
            still_nan_evi,
            np.nanmedian(evi_filled, axis=2, keepdims=True),
            evi_filled
        )

    return ndvi_arr, evi_arr, ndvi_filled, evi_filled, n_valid_ndvi, n_valid_evi, meta


def plot_random_pixel_diagnostics(year: int, n_pixels: int = 6, seed: int = None,
                                   save_path: str = None):
    """
    Diagnostic plot: pick `n_pixels` random VALID pixels (EOS detected,
    enough valid months in both indices) for `year`, and show:
      - raw + smoothed NDVI
      - raw + smoothed EVI
      - each index's own dynamic threshold
      - the detected EOS month (from the rule-based algorithm, i.e.
        BEFORE any Random Forest training)

    This is purely a sanity check on the label-generation algorithm.
    """
    ndvi_arr, evi_arr, ndvi_filled, evi_filled, n_valid_ndvi, n_valid_evi, _ = \
        load_and_prepare_year(year)

    eos, details = compute_eos_detailed(ndvi_filled, evi_filled)

    valid_mask = ((n_valid_ndvi >= MIN_VALID_MONTHS) &
                  (n_valid_evi >= MIN_VALID_MONTHS) &
                  (eos > 0))
    rows_idx, cols_idx = np.where(valid_mask)

    if len(rows_idx) == 0:
        print(f"  [diagnostic] No valid pixels found for {year}, skipping plot.")
        return

    rng = np.random.default_rng(seed)
    n_pick = min(n_pixels, len(rows_idx))
    chosen = rng.choice(len(rows_idx), size=n_pick, replace=False)

    months = np.arange(1, 13)
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    axes = axes.ravel()

    for ax_i, idx in enumerate(chosen):
        ax = axes[ax_i]
        r, c = rows_idx[idx], cols_idx[idx]

        raw_ndvi = ndvi_arr[r, c, :]
        raw_evi  = evi_arr[r, c, :]
        sm_ndvi  = details["smoothed_ndvi"][r, c, :]
        sm_evi   = details["smoothed_evi"][r, c, :]
        thr_ndvi = details["threshold_ndvi"][r, c, 0]
        thr_evi  = details["threshold_evi"][r, c, 0]
        eos_month = int(eos[r, c])

        ax.plot(months, raw_ndvi, "o--", color="tab:blue", alpha=0.5, linewidth=1,
                label="Raw NDVI")
        ax.plot(months, sm_ndvi, "-", color="tab:blue", linewidth=2,
                label="Smoothed NDVI")
        ax.axhline(thr_ndvi, color="tab:blue", linestyle=":", alpha=0.7,
                   label="Threshold NDVI (20%)")

        ax.plot(months, raw_evi, "s--", color="darkorange", alpha=0.5, linewidth=1,
                label="Raw EVI")
        ax.plot(months, sm_evi, "-", color="darkorange", linewidth=2,
                label="Smoothed EVI")
        ax.axhline(thr_evi, color="darkorange", linestyle=":", alpha=0.7,
                   label="Threshold EVI (20%)")

        if eos_month > 0:
            ax.axvline(eos_month, color="red", linewidth=2.5,
                       label=f"EOS (m{eos_month})")

        ax.set_title(f"Pixel ({r},{c}) — EOS: month {eos_month}  "
                     f"[NDVI {n_valid_ndvi[r, c]}/12, EVI {n_valid_evi[r, c]}/12]")
        ax.set_xticks(months)
        ax.set_xticklabels(MONTH_NAMES, rotation=45)
        ax.set_xlabel("Month")
        ax.set_ylabel("Index value")
        ax.grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle(f"{year} — End-of-Season diagnostic (NDVI + EVI)  |  "
                 f"threshold = 20%  |  min valid months = {MIN_VALID_MONTHS}/12",
                 y=1.14, fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Diagnostic plot saved -> {save_path}")
    plt.show()
    plt.close(fig)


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

    ndvi_arr, evi_arr, ndvi_filled, evi_filled, n_valid_ndvi, n_valid_evi, meta = \
        load_and_prepare_year(year)

    eos = compute_eos(ndvi_filled, evi_filled)

    # Mask out pixels with too few valid months in EITHER index
    eos[(n_valid_ndvi < MIN_VALID_MONTHS) | (n_valid_evi < MIN_VALID_MONTHS)] = 0

    meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
    with rio.open(op, "w", **meta) as dst:
        dst.write(eos, 1)

    valid_pct = 100 * np.sum(eos > 0) / eos.size
    print(f"  {year}: saved  ({valid_pct:.1f}% valid pixels)")


# =============================================================================
#  STEP 1.5 — DIAGNOSTIC PLOT (sanity check BEFORE any RF training)
#
#  Shows 6 randomly chosen pixels from DIAG_YEAR: raw + smoothed NDVI/EVI,
#  each index's own threshold, and the EOS month detected purely by the
#  rule-based algorithm above. This lets you visually confirm the algorithm
#  behaves sensibly before spending time training a model on its output.
# =============================================================================

print("\n" + "="*60)
print(f"STEP 1.5 — Diagnostic plot ({DIAG_YEAR}, {DIAG_N_PIXELS} random pixels)")
print("="*60)

diag_path = os.path.join(METRICS_DIR, f"{DIAG_YEAR}_EOS_diagnostic_pixels.png")
plot_random_pixel_diagnostics(DIAG_YEAR, n_pixels=DIAG_N_PIXELS,
                               seed=DIAG_SEED, save_path=diag_path)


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
        arr = ds.read()           # (24, rows, cols): 12 NDVI + 12 EVI
    with rio.open(op) as ds:
        eos = ds.read(1)          # (rows, cols)

    # Flatten to pixel rows: each pixel becomes a sample of 24 features
    # (12 NDVI + 12 EVI, in that order)
    X = arr.reshape(24, -1).T    # (rows*cols, 24)
    y = eos.reshape(-1)          # (rows*cols,)

    # Keep only pixels where EOS was successfully detected
    valid = y > 0
    # Mirror the MIN_VALID_MONTHS criterion used in STEP 1, per index
    n_valid_ndvi_flat = (~np.isnan(X[:, :12])).sum(axis=1)
    n_valid_evi_flat  = (~np.isnan(X[:, 12:24])).sum(axis=1)
    valid = valid & (n_valid_ndvi_flat >= MIN_VALID_MONTHS) & (n_valid_evi_flat >= MIN_VALID_MONTHS)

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

# Feature names, classes for readable plots later
FEATURE_NAMES = [f"NDVI_{m}" for m in MONTH_NAMES] + [f"EVI_{m}" for m in MONTH_NAMES]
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

# Free large arrays we no longer need - X_all/X_train/X_test can be sizeable
# (millions of rows x 24 columns) and holding onto them risks memory
# exhaustion later in this same process.
import gc
del X_all, X_list, y_list
gc.collect()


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
n_features = len(FEATURE_NAMES)

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(range(n_features), importances[order],
       color=plt.cm.RdYlGn(importances[order] / importances.max()))
ax.set_xticks(range(n_features))
ax.set_xticklabels([FEATURE_NAMES[i] for i in order], rotation=45, ha="right")
ax.set_ylabel("Importance (sum = 1.0)")
ax.set_title("Feature importance — which month/index matters most for EOS?")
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


print("\n" + "="*60)
print("TRAINING COMPLETE")
print(f"Model saved to: {MODEL_PATH}")
print(f"Metrics/plots saved to: {METRICS_DIR}")
print("Run 4_eos_rf_infer.py to predict on a new year.")
print("="*60)