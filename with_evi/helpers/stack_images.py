# stack_images.py

import os
import glob
import rasterio

def stack_yearly_images(base_dir, output_dir=None, years=range(2017, 2026)):
    """
    Stack monthly satellite images into yearly multi-band GeoTIFFs.

    Args:
        base_dir (str):    Path to the folder containing year subfolders.
        output_dir (str):  Where to save stacked TIFs. Defaults to base_dir.
        years (iterable):  Years to process. Defaults to 2017–2025.
    """
    if output_dir is None:
        output_dir = base_dir

    for year in years:
        year_folder = os.path.join(base_dir, str(year))

        if not os.path.isdir(year_folder):
            print(f"[SKIP] Folder not found: {year_folder}")
            continue

        all_tifs = glob.glob(os.path.join(year_folder, "*.tif"))
        tif_files = sorted([f for f in all_tifs if "openEO" in os.path.basename(f)])

        if not tif_files:
            print(f"[SKIP] No .tif files found in: {year_folder}")
            continue

        print(f"\n[{year}] Found {len(tif_files)} files:")
        for f in tif_files:
            print(f"  {os.path.basename(f)}")

        if len(tif_files) != 12:
            print(f"  WARNING: expected 12 monthly files, found {len(tif_files)}. "
                  f"Downstream scripts assume exactly 12 months per index "
                  f"(bands 1-12 = NDVI, 13-24 = EVI) - a missing month will "
                  f"misalign that slicing.")

        with rasterio.open(tif_files[0]) as src:
            meta = src.meta.copy()
            bands_per_file = src.count

        # Sanity check: every monthly file must have the same band count
        # (e.g. 2 bands: NDVI, EVI). A mismatch here would silently corrupt
        # the stacked output's band layout.
        for f in tif_files:
            with rasterio.open(f) as src:
                if src.count != bands_per_file:
                    raise ValueError(
                        f"[{year}] Band count mismatch: {os.path.basename(f)} "
                        f"has {src.count} bands, expected {bands_per_file} "
                        f"(from {os.path.basename(tif_files[0])})"
                    )

        print(f"  Bands per monthly file: {bands_per_file} "
              f"(expected 2 = NDVI, EVI)")

        total_bands = len(tif_files) * bands_per_file
        meta.update({"count": total_bands, "compress": "lzw", "bigtiff": "IF_SAFER"})

        output_path = os.path.join(output_dir, f"{year}_stacked.tif")

        with rasterio.open(output_path, "w", **meta) as dst:
            band_index = 1
            # Loop by band position FIRST (e.g. band 1 = NDVI, band 2 = EVI
            # in each monthly file), across ALL months, so the output stack
            # is grouped contiguously: bands 1..12 = NDVI (Jan-Dec),
            # bands 13..24 = EVI (Jan-Dec) - NOT interleaved per month.
            # This must stay in sync with whatever band order the monthly
            # openEO job produces (see merge_cubes/add_dimension order in
            # 1_monthly-ndvi-evi.py).
            for b in range(1, bands_per_file + 1):
                for tif_path in tif_files:
                    with rasterio.open(tif_path) as src:
                        data = src.read(b)
                        dst.write(data, band_index)
                        date_tag = os.path.splitext(os.path.basename(tif_path))[0].replace("openEO_", "")
                        dst.update_tags(band_index, name=f"{date_tag}_B{b}")
                        band_index += 1

        print(f"  ✓ Saved: {output_path}  ({total_bands} bands)")

    print("\nDone!")

# Add at the bottom of stack_images.py to allow both usages
if __name__ == "__main__":
    stack_yearly_images(r"\\192.168.1.5\kartECO SHARED\Projects\Exoteriko\K214 - IT4EST\Working_files\Plans_Annexes\Processing\Deliverable_4.5\05_Phenology\Inputs\Training_data_evi")