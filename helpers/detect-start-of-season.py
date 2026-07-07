import numpy as np
import rasterio as rio
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

satpath = r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data\2025_stacked.tif"

ds = rio.open(satpath)
arr = ds.read()  # (time, rows, cols)

# Move bands → last axis (rows, cols, time)
arr = np.moveaxis(arr, 0, -1)

nrows, ncols, nbands = arr.shape  # nbands = 12

# --- Handle NaNs (temporary fill for filtering) ---
nan_mask = np.isnan(arr)
arr_filled = np.where(nan_mask, np.nanmedian(arr, axis=2, keepdims=True), arr)

# --- 1. Smooth with Savitzky-Golay ---
# window_length must be odd and <= number of bands
smoothed = savgol_filter(arr_filled, window_length=5, polyorder=2, axis=2)

# --- 2. Compute threshold per pixel ---
ndvi_min = np.min(smoothed, axis=2)
ndvi_max = np.max(smoothed, axis=2)

# Example threshold: 20% of seasonal amplitude
threshold = ndvi_min + 0.2 * (ndvi_max - ndvi_min)

# Expand threshold to match time dimension
threshold_expanded = threshold[:, :, np.newaxis]

# --- 3. Detect increasing phase ---
diff = np.diff(smoothed, axis=2)
diff = np.concatenate([diff, diff[:, :, -1][:, :, np.newaxis]], axis=2)

increasing = diff > 0

# --- 4. Detect threshold crossing ---
above_threshold = smoothed > threshold_expanded

# Combine conditions
condition = above_threshold & increasing

# --- 5. Get first month where condition is True ---
# If no True exists, argmax returns 0 → we fix later
sos = np.argmax(condition, axis=2) + 1

# --- 6. Handle pixels with no valid SOS ---
no_sos_mask = ~np.any(condition, axis=2)
sos[no_sos_mask] = 0

# Restore original NaN pixels
sos[np.isnan(arr).any(axis=2)] = 0

sos = sos.astype(np.uint8)

# --- Save output ---
meta = ds.meta.copy()
meta.update({
    "count": 1,
    "dtype": "uint8",
    "nodata": 0
})

outpath = satpath.replace(".tif", "_SOS_savgol.tif")

with rio.open(outpath, "w", **meta) as dst:
    dst.write(sos, 1)

print("SOS raster saved to:", outpath)

# Number of random pixels
n_samples = 6

rows = arr.shape[0]
cols = arr.shape[1]

# Random pixel indices
rand_rows = np.random.randint(0, rows, n_samples)
rand_cols = np.random.randint(0, cols, n_samples)

months = np.arange(1, 13)

plt.figure(figsize=(15, 10))

for k in range(n_samples):
    i = rand_rows[k]
    j = rand_cols[k]

    raw_ts = arr[i, j, :]
    smooth_ts = smoothed[i, j, :]
    thr = threshold[i, j]
    sos_month = sos[i, j]

    # Skip invalid pixels
    if sos_month == 0:
        continue

    plt.subplot(2, 3, k + 1)

    # Raw NDVI
    plt.plot(months, raw_ts, 'o--', label='Raw NDVI')

    # Smoothed NDVI
    plt.plot(months, smooth_ts, '-', linewidth=2, label='Smoothed NDVI')

    # Threshold line
    plt.axhline(y=thr, color='green', linestyle='--', label='Threshold')

    # SOS vertical line
    plt.axvline(x=sos_month, color='red', linestyle='-', label='SOS')

    plt.title(f'Pixel ({i},{j}) - SOS: {sos_month}')
    plt.xlabel('Month')
    plt.ylabel('NDVI')
    plt.xticks(months)
    plt.grid(True)

    # Avoid repeated legends clutter
    if k == 0:
        plt.legend()

plt.tight_layout()
plt.show()
