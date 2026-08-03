"""
=============================================================================
  VEGETATION END-OF-SEASON (EOS) DETECTION — INFERENCE ONLY
  (NDVI + EVI combined)
=============================================================================
  This script ONLY runs inference using a model already trained and saved
  by 3_eos_rf_train.py. Run the training script first if MODEL_PATH does
  not exist yet.

  Steps:
    1. Load the saved Random Forest model.
    2. Load INFER_YEAR's stacked NDVI+EVI GeoTIFF.
    3. Apply the exact same preprocessing used during training (gap-filling,
       MIN_VALID_MONTHS masking).
    4. Predict EOS month per valid pixel.
    5. Save the predicted raster, print a summary, and (if the algorithmic
       EOS label for INFER_YEAR also exists) plot a side-by-side comparison.

  ASSUMPTION: "{year}_stacked.tif" files must have 24 bands:
    bands 1-12  = monthly NDVI (Jan-Dec)
    bands 13-24 = monthly EVI  (Jan-Dec)
=============================================================================
"""

import os
import numpy as np
import rasterio as rio
import matplotlib.pyplot as plt
import joblib

# =============================================================================
#  CONFIGURATION — must match 3_eos_rf_train.py
# =============================================================================

BASE_PATH  = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data_evi"

INFER_YEAR = 2025   # year to predict

MODEL_PATH  = os.path.join(BASE_PATH, "eos_rf_model.joblib")
METRICS_DIR = os.path.join(BASE_PATH, "metrics_eos")
os.makedirs(METRICS_DIR, exist_ok=True)

# Minimum number of valid (non-NaN) months a pixel must have to be predicted.
# Must match the value used in 3_eos_rf_train.py.
MIN_VALID_MONTHS = 8

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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
    Pixels that are entirely NaN across all 12 months are left as NaN.
    (Identical to the version used in 3_eos_rf_train.py - keep in sync.)
    """
    rows, cols, months = arr.shape
    x = np.arange(months, dtype=float)

    flat = arr.reshape(-1, months)
    flat_mask = nan_mask.reshape(-1, months)

    partial_gap = flat_mask.any(axis=1) & ~flat_mask.all(axis=1)

    out = flat.copy()
    for i in np.where(partial_gap)[0]:
        y, m = flat[i], flat_mask[i]
        out[i, m] = np.interp(x[m], x[~m], y[~m])

    return out.reshape(rows, cols, months)


# =============================================================================
#  STEP 1 — LOAD MODEL
# =============================================================================

print("\n" + "="*60)
print(f"Inference on {INFER_YEAR}")
print("="*60)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        f"Run 3_eos_rf_train.py first to train and save the model."
    )

rf_loaded = joblib.load(MODEL_PATH)
# Force single-process prediction. RandomForestClassifier.predict() uses
# n_jobs worker PROCESSES by default, and each process gets its own full
# copy of the input array - on a 22M-pixel image that multiplies memory
# use by the core count and can exhaust RAM even when a single-process
# pass would fit comfortably.
rf_loaded.n_jobs = 1
print(f"  Model loaded from: {MODEL_PATH}")

infer_stacked = stacked_path(INFER_YEAR)

if not os.path.exists(infer_stacked):
    raise FileNotFoundError(f"Stacked file not found: {infer_stacked}")


# =============================================================================
#  STEP 2 — LOAD & PREPROCESS THE TARGET YEAR (identical to training STEP 1)
# =============================================================================

with rio.open(infer_stacked) as ds:
    arr_infer = ds.read()         # (24, rows, cols): 12 NDVI + 12 EVI
    meta_infer = ds.meta.copy()
    nrows, ncols = ds.height, ds.width

ndvi_infer_t = np.moveaxis(arr_infer[:12], 0, -1)      # (rows, cols, 12)
evi_infer_t  = np.moveaxis(arr_infer[12:24], 0, -1)    # (rows, cols, 12)

# Guard against EVI denominator-near-zero blowups (+-inf / absurd magnitudes)
# breaking savgol_filter's internal linear algebra - same fix as training.
evi_infer_t = np.where(np.isinf(evi_infer_t) | (np.abs(evi_infer_t) > 3), np.nan, evi_infer_t)

nan_mask_ndvi_inf = np.isnan(ndvi_infer_t)
nan_mask_evi_inf  = np.isnan(evi_infer_t)
n_valid_ndvi_inf  = (~nan_mask_ndvi_inf).sum(axis=2)    # (rows, cols)
n_valid_evi_inf   = (~nan_mask_evi_inf).sum(axis=2)     # (rows, cols)

# Fill gaps by linear interpolation (same as training), per index
ndvi_infer_filled = fill_temporal_gaps(ndvi_infer_t, nan_mask_ndvi_inf)
evi_infer_filled  = fill_temporal_gaps(evi_infer_t, nan_mask_evi_inf)

# Fallback for all-NaN pixels, per index
still_nan_ndvi_inf = np.isnan(ndvi_infer_filled)
if still_nan_ndvi_inf.any():
    ndvi_infer_filled = np.where(
        still_nan_ndvi_inf,
        np.nanmedian(ndvi_infer_filled, axis=2, keepdims=True),
        ndvi_infer_filled
    )
still_nan_evi_inf = np.isnan(evi_infer_filled)
if still_nan_evi_inf.any():
    evi_infer_filled = np.where(
        still_nan_evi_inf,
        np.nanmedian(evi_infer_filled, axis=2, keepdims=True),
        evi_infer_filled
    )

# --- flatten to pixel rows, 24 features (12 NDVI + 12 EVI) ---
X_infer = np.concatenate(
    [ndvi_infer_filled.reshape(-1, 12), evi_infer_filled.reshape(-1, 12)],
    axis=1
)   # (rows*cols, 24)

# --- valid pixels: same MIN_VALID_MONTHS criterion as training, per index ---
valid_infer = ((n_valid_ndvi_inf >= MIN_VALID_MONTHS) &
               (n_valid_evi_inf >= MIN_VALID_MONTHS)).reshape(-1)

# Fill any residual NaNs in the feature matrix with row medians
nan_in_X_inf = np.isnan(X_infer)
if nan_in_X_inf.any():
    row_medians_inf = np.nanmedian(X_infer, axis=1, keepdims=True)
    X_infer = np.where(nan_in_X_inf, row_medians_inf, X_infer)


# =============================================================================
#  STEP 3 — PREDICT
# =============================================================================

y_infer = np.zeros(nrows * ncols, dtype=np.uint8)
# Predict in chunks to keep peak memory bounded, regardless of how many
# valid pixels the image has (millions of pixels x 24 features x all trees'
# intermediate output can otherwise exceed available RAM in one shot).
PREDICT_CHUNK_SIZE = 200_000

X_valid_infer = X_infer[valid_infer]
n_valid_pixels = X_valid_infer.shape[0]
predictions = np.empty(n_valid_pixels, dtype=np.uint8)

for start in range(0, n_valid_pixels, PREDICT_CHUNK_SIZE):
    end = min(start + PREDICT_CHUNK_SIZE, n_valid_pixels)
    predictions[start:end] = rf_loaded.predict(X_valid_infer[start:end])
    print(f"  Predicted {end:,} / {n_valid_pixels:,} valid pixels", end="\r")

print()  # newline after the progress counter
y_infer[valid_infer] = predictions

eos_predicted = y_infer.reshape(nrows, ncols)

meta_infer.update({"count": 1, "dtype": "uint8", "nodata": 0})
out_path = stacked_path(INFER_YEAR).replace(".tif", "_EOS_predicted.tif")
with rio.open(out_path, "w", **meta_infer) as dst:
    dst.write(eos_predicted, 1)

valid_pct = 100 * np.sum(eos_predicted > 0) / eos_predicted.size
print(f"  Predicted EOS raster saved -> {out_path}")
print(f"  Valid pixels: {valid_pct:.1f}%")
print(f"  EOS month distribution:")
for m in range(1, 13):
    cnt = np.sum(eos_predicted == m)
    if cnt > 0:
        print(f"    {MONTH_NAMES[m-1]:>3} : {cnt:>8,} pixels  "
              f"({100*cnt/eos_predicted.size:.1f}%)")


# =============================================================================
#  STEP 4 — QUICK VISUAL COMPARISON (algorithmic vs RF, if available)
# =============================================================================

cmap = plt.cm.get_cmap("RdYlGn_r", 12)
cmap.set_under("lightgrey")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

algo_path = eos_path(INFER_YEAR)
if os.path.exists(algo_path):
    with rio.open(algo_path) as ds:
        eos_algo = ds.read(1).astype(float)
    eos_algo[eos_algo == 0] = np.nan
    im0 = axes[0].imshow(eos_algo, cmap=cmap, vmin=1, vmax=12)
    axes[0].set_title(f"{INFER_YEAR} - Algorithmic EOS")
    plt.colorbar(im0, ax=axes[0], ticks=range(1, 13), label="EOS month")
else:
    axes[0].set_visible(False)

eos_pred_plot = eos_predicted.astype(float)
eos_pred_plot[eos_pred_plot == 0] = np.nan
im1 = axes[1].imshow(eos_pred_plot, cmap=cmap, vmin=1, vmax=12)
axes[1].set_title(f"{INFER_YEAR} - RF Predicted EOS")
plt.colorbar(im1, ax=axes[1], ticks=range(1, 13), label="EOS month")

plt.tight_layout()
map_path = os.path.join(METRICS_DIR, f"{INFER_YEAR}_EOS_comparison.png")
plt.savefig(map_path, dpi=150)
plt.show()
print(f"  Comparison map saved -> {map_path}")

print("\n" + "="*60)
print("INFERENCE COMPLETE")
print("="*60)