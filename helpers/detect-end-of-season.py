import numpy as np
import rasterio as rio
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

satpath = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data\2025_stacked.tif"

# Minimum number of valid (non-NaN) months a pixel must have to be processed.
# Pixels with fewer valid months are masked out (EOS = 0).
# e.g. 9 means: up to 4 cloudy/missing months are tolerated out of 12.
MIN_VALID_MONTHS = 8

ds = rio.open(satpath)
arr = ds.read()  # (time, rows, cols)

# Move bands → last axis (rows, cols, time)
arr = np.moveaxis(arr, 0, -1)

nrows, ncols, nbands = arr.shape  # nbands = 12

# --- Handle NaNs ---
nan_mask    = np.isnan(arr)
n_valid     = (~nan_mask).sum(axis=2)   # (rows, cols) — how many months have data

# Fill missing months with per-pixel median so smoothing doesn't break
arr_filled = np.where(nan_mask, np.nanmedian(arr, axis=2, keepdims=True), arr)

# --- 1. Smooth with Savitzky-Golay ---
smoothed = savgol_filter(arr_filled, window_length=5, polyorder=2, axis=2)

# --- 2. Compute threshold per pixel ---
ndvi_min = np.min(smoothed, axis=2)
ndvi_max = np.max(smoothed, axis=2)

EOS_THRESHOLD_FRACTION = 0.20
threshold          = ndvi_min + EOS_THRESHOLD_FRACTION * (ndvi_max - ndvi_min)
threshold_expanded = threshold[:, :, np.newaxis]

# --- 3. Post-peak mask ---
peak_month = np.argmax(smoothed, axis=2)                 # (rows, cols), 0-based
month_idx  = np.arange(12)[np.newaxis, np.newaxis, :]   # (1, 1, 12)
post_peak  = month_idx > peak_month[:, :, np.newaxis]   # (rows, cols, 12)

# --- 4. EOS condition ---
condition = (smoothed < threshold_expanded) & post_peak

# --- 5. Get first post-peak month where condition is True ---
eos = np.argmax(condition, axis=2) + 1

# --- 6. Mask invalid pixels ---
# Only discard pixels where the algorithm found no crossing
eos[~np.any(condition, axis=2)] = 0
# Discard pixels with too few valid months (not "any NaN" — that was the bug)
eos[n_valid < MIN_VALID_MONTHS]  = 0

eos = eos.astype(np.uint8)

# --- Save output ---
meta = ds.meta.copy()
meta.update({"count": 1, "dtype": "uint8", "nodata": 0})
outpath = satpath.replace(".tif", "_EOS_savgol.tif")
with rio.open(outpath, "w", **meta) as dst:
    dst.write(eos, 1)
print(f"EOS raster saved to: {outpath}")

valid_px = np.sum(eos > 0)
print(f"Valid EOS pixels: {valid_px:,} / {nrows*ncols:,}  ({100*valid_px/(nrows*ncols):.1f}%)")

# --- Plot: sample ONLY from pixels where EOS was detected ---
n_samples    = 6
months       = np.arange(1, 13)
month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

valid_coords = np.argwhere(eos > 0)

if len(valid_coords) == 0:
    print("No valid EOS pixels found — nothing to plot.")
else:
    chosen = valid_coords[
        np.random.default_rng(42).choice(len(valid_coords),
                                          min(n_samples, len(valid_coords)),
                                          replace=False)
    ]

    plt.figure(figsize=(15, 10))

    for k, (i, j) in enumerate(chosen):
        raw_ts    = arr[i, j, :]
        smooth_ts = smoothed[i, j, :]
        thr       = threshold[i, j]
        eos_month = eos[i, j]
        peak_m    = peak_month[i, j] + 1

        plt.subplot(2, 3, k + 1)
        plt.plot(months, raw_ts,    'o--', color='steelblue', label='Raw NDVI')
        plt.plot(months, smooth_ts, '-',   color='steelblue', linewidth=2, label='Smoothed')
        plt.axhline(y=thr,       color='green',  linestyle='--', linewidth=1.5,
                    label=f'Threshold ({EOS_THRESHOLD_FRACTION*100:.0f}%)')
        #plt.axvline(x=peak_m,    color='blue',   linestyle=':',  linewidth=1.5,
                    #label=f'Peak (m{peak_m})')
        plt.axvline(x=eos_month, color='orange', linestyle='-',  linewidth=2,
                    label=f'EOS (m{eos_month})')
        plt.title(f'Pixel ({i},{j}) — EOS: month {eos_month}  [{n_valid[i,j]}/12 months]')
        plt.xlabel('Month')
        plt.ylabel('NDVI')
        plt.xticks(months, month_labels, rotation=45, fontsize=8)
        plt.grid(True, alpha=0.4)
        if k == 0:
            plt.legend(fontsize=8)

    plt.suptitle(f"End-of-Season  |  threshold = {EOS_THRESHOLD_FRACTION*100:.0f}%  |  min valid months = {MIN_VALID_MONTHS}/12", fontsize=13)
    plt.tight_layout()
    plt.show()
