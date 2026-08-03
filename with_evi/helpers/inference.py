import os
import numpy as np
import rasterio as rio
import joblib
import matplotlib.pyplot as plt

# =============================================================================
#  CONFIGURATION  
# =============================================================================

BASE_PATH   = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data_evi"

INFER_YEAR  = 2025   # year to predict

MODEL_PATH  = os.path.join(BASE_PATH, "sos_rf_model.joblib")
METRICS_DIR = os.path.join(BASE_PATH, "metrics_sos")
os.makedirs(METRICS_DIR, exist_ok=True)

# Minimum number of valid (non-NaN) months a pixel must have, per index,
# to be predicted. Must match the value used during training.
MIN_VALID_MONTHS = 8

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]


# =============================================================================
#  HELPER FUNCTIONS  (same logic as training script)
# =============================================================================

def stacked_path(year: int) -> str:
    return os.path.join(BASE_PATH, f"{year}_stacked.tif")

def sos_path(year: int) -> str:
    return stacked_path(year).replace(".tif", "_SOS_savgol.tif")


def fill_temporal_gaps(arr: np.ndarray, nan_mask: np.ndarray) -> np.ndarray:
    """
    Fill missing months by linear interpolation along the time axis (axis 2).
    Pixels that are entirely NaN across all 12 months are left as NaN.
    """
    rows, cols, months = arr.shape
    x = np.arange(months, dtype=float)

    flat      = arr.reshape(-1, months)
    flat_mask = nan_mask.reshape(-1, months)

    partial_gap = flat_mask.any(axis=1) & ~flat_mask.all(axis=1)

    out = flat.copy()
    for i in np.where(partial_gap)[0]:
        y, m = flat[i], flat_mask[i]
        out[i, m] = np.interp(x[m], x[~m], y[~m])

    return out.reshape(rows, cols, months)


# =============================================================================
#  INFERENCE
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
        arr_infer = ds.read()         # (24, rows, cols): 12 NDVI + 12 EVI
        meta_infer = ds.meta.copy()
        nrows, ncols = ds.height, ds.width

    # --- replace NaNs with per-pixel median (same as in training), per index ---
    ndvi_infer_t = np.moveaxis(arr_infer[:12], 0, -1)      # (rows, cols, 12)
    evi_infer_t  = np.moveaxis(arr_infer[12:24], 0, -1)    # (rows, cols, 12)

    nan_mask_ndvi_infer = np.isnan(ndvi_infer_t)
    ndvi_infer_filled = np.where(
        nan_mask_ndvi_infer,
        np.nanmedian(ndvi_infer_t, axis=2, keepdims=True),
        ndvi_infer_t
    )
    nan_mask_evi_infer = np.isnan(evi_infer_t)
    evi_infer_filled = np.where(
        nan_mask_evi_infer,
        np.nanmedian(evi_infer_t, axis=2, keepdims=True),
        evi_infer_t
    )

    # --- flatten to pixel rows, 24 features (12 NDVI + 12 EVI) ---
    X_infer = np.concatenate(
        [ndvi_infer_filled.reshape(-1, 12), evi_infer_filled.reshape(-1, 12)],
        axis=1
    )   # (rows*cols, 24)

    # --- identify valid (non-NaN) pixels: invalid if either index has any gap ---
    valid_infer = ~(nan_mask_ndvi_infer.any(axis=2) | nan_mask_evi_infer.any(axis=2)).reshape(-1)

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