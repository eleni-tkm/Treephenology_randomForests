"""
=============================================================================
  VEGETATION START-OF-SEASON (SOS) DETECTION — RANDOM FOREST PIPELINE
=============================================================================
  Full workflow:
    STEP 1  — Generate SOS labels for every year using the threshold algorithm
    STEP 2  — Assemble training dataset (X = raw NDVI, y = SOS month)
    STEP 3  — Train Random Forest classifier
    STEP 4  — Evaluate: accuracy, confusion matrix, classification report,
                         feature importance
    STEP 5  — Inference on a new year  →  predicted SOS raster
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
import matplotlib.colors as mcolors
import joblib   # to save / load the trained model

# =============================================================================
#  CONFIGURATION  —  edit these paths to match your setup
# =============================================================================

BASE_PATH   = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data"

TRAIN_YEARS = [2017, 2018, 2019, 2021, 2023]   # 2017 – 2024 used for training
INFER_YEAR  = 2025                      # year to predict

MODEL_PATH  = os.path.join(BASE_PATH, "sos_rf_model.joblib")   # where model is saved
METRICS_DIR = os.path.join(BASE_PATH, "metrics")               # where plots are saved
os.makedirs(METRICS_DIR, exist_ok=True)

# Savitzky-Golay parameters (must stay the same in STEP 1 and STEP 5)
SG_WINDOW   = 5
SG_POLYORD  = 2

# Random Forest parameters
N_TREES     = 200
MAX_SAMPLES = 500_000   # cap pixels per year to avoid memory issues
RANDOM_SEED = 42


# =============================================================================
#  HELPER FUNCTIONS
# =============================================================================

def stacked_path(year: int) -> str:
    return os.path.join(BASE_PATH, f"{year}_stacked.tif")

def sos_path(year: int) -> str:
    return stacked_path(year).replace(".tif", "_SOS_savgol.tif")


def compute_sos(arr_filled: np.ndarray) -> np.ndarray:
    """
    Apply the Savitzky-Golay + threshold-crossing SOS algorithm.

    Parameters
    ----------
    arr_filled : ndarray  (rows, cols, 12)
        NDVI time-series with NaNs already replaced by the pixel median.

    Returns
    -------
    sos : ndarray  (rows, cols)  uint8
        Month number 1-12 of first detected SOS, 0 = not detected.
    """
    # --- smooth ---
    smoothed = savgol_filter(arr_filled, window_length=SG_WINDOW,
                             polyorder=SG_POLYORD, axis=2)

    # --- per-pixel dynamic threshold: min + 20 % of amplitude ---
    ndvi_min = np.min(smoothed, axis=2)
    ndvi_max = np.max(smoothed, axis=2)
    threshold = (ndvi_min + 0.2 * (ndvi_max - ndvi_min))[:, :, np.newaxis]

    # --- increasing trend ---
    diff = np.diff(smoothed, axis=2)
    # pad to keep shape (12)  →  repeat last difference
    diff = np.concatenate([diff, diff[:, :, -1:]], axis=2)

    # --- combine conditions ---
    condition = (smoothed > threshold) & (diff > 0)

    # argmax returns the INDEX of the first True (0-based) → add 1 for month number
    # If no True exists, argmax returns 0, which we overwrite with 0 below
    sos = np.argmax(condition, axis=2).astype(np.uint8) + 1
    sos[~np.any(condition, axis=2)] = 0   # no valid SOS found

    return sos


# =============================================================================
#  STEP 1 — GENERATE SOS LABEL RASTERS FOR EVERY TRAINING YEAR
# =============================================================================

print("\n" + "="*60)
print("STEP 1 — Generating SOS label rasters")
print("="*60)

for year in TRAIN_YEARS:
    sp = stacked_path(year)
    op = sos_path(year)

    if os.path.exists(op):
        print(f"  {year}: already exists, skipping.")
        continue

    if not os.path.exists(sp):
        print(f"  {year}: stacked file NOT FOUND — skipping: {sp}")
        continue

    with rio.open(sp) as ds:
        arr = ds.read()               # (12, rows, cols)
        meta = ds.meta.copy()

    arr = np.moveaxis(arr, 0, -1)    # → (rows, cols, 12)

    # Replace NaNs with per-pixel median before smoothing
    nan_mask  = np.isnan(arr)
    arr_filled = np.where(nan_mask,
                          np.nanmedian(arr, axis=2, keepdims=True),
                          arr)

    sos = compute_sos(arr_filled)

    # Restore original NaN pixels → SOS = 0
    sos[nan_mask.any(axis=2)] = 0

    meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
    with rio.open(op, "w", **meta) as dst:
        dst.write(sos, 1)

    valid_pct = 100 * np.sum(sos > 0) / sos.size
    print(f"  {year}: saved  ({valid_pct:.1f}% valid pixels)")


# =============================================================================
#  STEP 2 — ASSEMBLE TRAINING DATASET
#
#  X  (features)  : raw NDVI values, one row per pixel  →  shape (N, 12)
#  y  (labels)    : SOS month 1-12                      →  shape (N,)
#
#  We use the RAW NDVI (not smoothed) as features so the model can
#  generalise from messy real-world signals.  The smoothing was only
#  needed by the rule-based algorithm to produce clean labels.
# =============================================================================

print("\n" + "="*60)
print("STEP 2 — Assembling training dataset")
print("="*60)

X_list, y_list = [], []

for year in TRAIN_YEARS:
    sp = stacked_path(year)
    op = sos_path(year)

    if not os.path.exists(sp) or not os.path.exists(op):
        print(f"  {year}: missing file(s), skipping.")
        continue

    with rio.open(sp) as ds:
        arr = ds.read()           # (12, rows, cols)
    with rio.open(op) as ds:
        sos = ds.read(1)          # (rows, cols)

    nrows, ncols = sos.shape
    # Flatten to pixel rows: each pixel becomes a sample of 12 features
    X = arr.reshape(12, -1).T     # (rows*cols, 12)
    y = sos.reshape(-1)           # (rows*cols,)

    # Keep only pixels where SOS was successfully detected
    valid = y > 0
    # Also remove pixels that contain any NaN in the NDVI time-series
    nan_pixel = np.isnan(X).any(axis=1)
    valid = valid & ~nan_pixel

    X_valid = X[valid]
    y_valid = y[valid]

    # Sub-sample if too many pixels (saves memory and speeds up training)
    if len(y_valid) > MAX_SAMPLES:
        idx = np.random.default_rng(RANDOM_SEED).choice(
            len(y_valid), MAX_SAMPLES, replace=False)
        X_valid = X_valid[idx]
        y_valid = y_valid[idx]

    X_list.append(X_valid)
    y_list.append(y_valid)
    print(f"  {year}: {len(y_valid):,} samples added")

X_all = np.vstack(X_list)
y_all = np.concatenate(y_list)

print(f"\n  Total training samples : {X_all.shape[0]:,}")
print(f"  Feature shape          : {X_all.shape}")
print(f"  SOS months present     : {np.unique(y_all)}")

# Month names for readable plots later
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
FEATURE_NAMES = [f"NDVI_{m}" for m in MONTH_NAMES]
CLASSES = sorted(np.unique(y_all))
CLASS_LABELS = [MONTH_NAMES[c-1] for c in CLASSES]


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
#    The fraction of test pixels where the predicted SOS month
#    exactly matches the true SOS month.
#
#  Example:
#    100 pixels tested; model is right on 82 → accuracy = 0.82 (82%)
#
#  Weakness:
#    If 90 % of pixels have SOS in March and you always predict
#    March, you get 90 % accuracy while being useless for every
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
#    Month 3: 95% correct.  Month 10: 60% correct.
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
#    "When I say March, how often am I right?"
#    Example: predicted March 200 times; 160 correct → Precision = 0.80
#
#  Recall    — of all true Month X pixels,
#              what fraction did I correctly predict as Month X?
#    "Of all real March pixels, how many did I catch?"
#    Example: 250 real March pixels; found 160 → Recall = 0.64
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
#              Pred Feb  Pred Mar  Pred Apr
#   True Feb [   85       12         3   ]   ← 85 correct, 12 misread as Mar
#   True Mar [    8       210        7   ]   ← 210 correct
#   True Apr [    2        9        95   ]   ← 95 correct
#
#  Useful insight: off-diagonal clusters tell you WHICH months
#  are confused with each other (e.g. March ↔ April).
# ------------------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=CLASS_LABELS)
disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=45)
ax.set_title("Confusion matrix — SOS month prediction\n"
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
#    April importance = 0.25 → the April NDVI is the single
#    most informative feature; March = 0.18 is second.
#    December = 0.01 → almost useless for predicting SOS.
#
#  This tells you WHICH months carry the most signal, useful
#  for future feature engineering or data collection decisions.
# ------------------------------------------------------------

importances = rf.feature_importances_
order = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(range(12), importances[order],
              color=plt.cm.RdYlGn(importances[order] / importances.max()))
ax.set_xticks(range(12))
ax.set_xticklabels([FEATURE_NAMES[i] for i in order], rotation=45, ha="right")
ax.set_ylabel("Importance (sum = 1.0)")
ax.set_title("Feature importance — which month NDVI matters most for SOS?")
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

    # --- replace NaNs with per-pixel median (same as in training) ---
    arr_infer_t = np.moveaxis(arr_infer, 0, -1)          # (rows, cols, 12)
    nan_mask_infer = np.isnan(arr_infer_t)
    arr_infer_filled = np.where(
        nan_mask_infer,
        np.nanmedian(arr_infer_t, axis=2, keepdims=True),
        arr_infer_t
    )

    # --- flatten to pixel rows ---
    X_infer = arr_infer_filled.reshape(-1, 12)            # (rows*cols, 12)

    # --- identify valid (non-NaN) pixels ---
    valid_infer = ~np.isnan(X_infer).any(axis=1)

    # --- predict only on valid pixels ---
    y_infer = np.zeros(nrows * ncols, dtype=np.uint8)
    y_infer[valid_infer] = rf_loaded.predict(X_infer[valid_infer])

    # --- reshape back to raster ---
    sos_predicted = y_infer.reshape(nrows, ncols)

    # --- save output raster ---
    meta_infer.update({"count": 1, "dtype": "uint8", "nodata": 0})
    out_path = stacked_path(INFER_YEAR).replace(
        ".tif", "_SOS_predicted.tif")
    with rio.open(out_path, "w", **meta_infer) as dst:
        dst.write(sos_predicted, 1)

    valid_pct = 100 * np.sum(sos_predicted > 0) / sos_predicted.size
    print(f"  Predicted SOS raster saved → {out_path}")
    print(f"  Valid pixels: {valid_pct:.1f}%")
    print(f"  SOS month distribution:")
    for m in range(1, 13):
        cnt = np.sum(sos_predicted == m)
        if cnt > 0:
            print(f"    {MONTH_NAMES[m-1]:>3} : {cnt:>8,} pixels  "
                  f"({100*cnt/sos_predicted.size:.1f}%)")

    # --- quick visual check ---
    cmap = plt.cm.get_cmap("RdYlGn", 12)
    cmap.set_under("lightgrey")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # compare algorithmic SOS (if it exists) vs predicted
    algo_path = sos_path(INFER_YEAR)
    if os.path.exists(algo_path):
        with rio.open(algo_path) as ds:
            sos_algo = ds.read(1).astype(float)
        sos_algo[sos_algo == 0] = np.nan
        im0 = axes[0].imshow(sos_algo, cmap=cmap, vmin=1, vmax=12)
        axes[0].set_title(f"{INFER_YEAR} — Algorithmic SOS")
        plt.colorbar(im0, ax=axes[0], ticks=range(1, 13),
                     label="SOS month")
    else:
        axes[0].set_visible(False)

    sos_pred_plot = sos_predicted.astype(float)
    sos_pred_plot[sos_pred_plot == 0] = np.nan
    im1 = axes[1].imshow(sos_pred_plot, cmap=cmap, vmin=1, vmax=12)
    axes[1].set_title(f"{INFER_YEAR} — RF Predicted SOS")
    plt.colorbar(im1, ax=axes[1], ticks=range(1, 13), label="SOS month")

    plt.tight_layout()
    map_path = os.path.join(METRICS_DIR, f"{INFER_YEAR}_SOS_comparison.png")
    plt.savefig(map_path, dpi=150)
    plt.show()
    print(f"  Comparison map saved → {map_path}")


print("\n" + "="*60)
print("ALL STEPS COMPLETE")
print("="*60)
