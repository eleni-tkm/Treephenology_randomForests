#Required packages
import json
import openeo
from openeo.processes import array_interpolate_linear
 
 
def generate_max_monthly_ndvi_evi(aoi_path, start_date, end_date):
    # Establishing connection to CDSE with openEO
    conn = openeo.connect("https://openeofed.dataspace.copernicus.eu").authenticate_oidc()
 
    # Load the given AOI must be in data folder
    with open(aoi_path) as f:
        aoi_geojson = json.load(f)
 
    # Load collections based on aoi and given spatial extend
    # B02 (blue) added for EVI, in addition to B04 (red) and B08 (nir)
    s2 = conn.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=aoi_geojson,
        temporal_extent=[start_date, end_date],
        bands=["B02", "B04", "B08", "SCL"]
       ) 
 
    # Scale red/NIR/blue to 0–1 (integers to reflectivity)
    blue = s2.band("B02") / 10000.0
    red = s2.band("B04") / 10000.0
    nir = s2.band("B08") / 10000.0
    scl = s2.band("SCL")
 
    # Mask clouds from the categorical SCL 3, 6, 8, 9, 10
    cloud_mask = (scl == 8) | (scl == 9) | (scl == 10) | (scl == 3)
    valid_mask = ~cloud_mask
    valid_mask_10m = valid_mask.resample_cube_spatial(red)
 
    # Apply mask
    blue_masked = blue.mask(valid_mask_10m)
    red_masked = red.mask(valid_mask_10m)
    nir_masked = nir.mask(valid_mask_10m)
 
    # Compute NDVI add a tiny number to avoid division with 0
    ndvi_s2 = (nir_masked - red_masked) / (nir_masked + red_masked + 1e-6)
 
    # Compute EVI (standard coefficients: G=2.5, C1=6, C2=7.5, L=1)
    G, C1, C2, L = 2.5, 6.0, 7.5, 1.0
    evi_s2 = G * (nir_masked - red_masked) / (
        nir_masked + C1 * red_masked - C2 * blue_masked + L + 1e-6
    )
 
    # Label each cube's band dimension so they can be told apart after merging
    ndvi_s2 = ndvi_s2.add_dimension(name="bands", label="NDVI", type="bands")
    evi_s2 = evi_s2.add_dimension(name="bands", label="EVI", type="bands")
 
    # Merge NDVI and EVI into a single multi-band cube
    indices_s2 = ndvi_s2.merge_cubes(evi_s2)
 
    # create monthly max composites for both indices in one go
    indices_s2 = indices_s2.aggregate_temporal_period("month", reducer="max")
 
    job = indices_s2.create_job(
        out_format="GTiff",
        title="max NDVI + EVI"
    )
 
    job.start()
    return job.job_id
 
 
def download_job(job_id, output_folder):
    conn = openeo.connect(
        "https://openeofed.dataspace.copernicus.eu"
    ).authenticate_oidc()
 
    job = conn.job(job_id)
 
    job.start_and_wait()
    job.get_results().download_files(output_folder)
 
 
if __name__ == "__main__":
 
    aoi_path = "data/one-plot.geojson"
 
    for year in range(2017, 2026):
        print(f"\n🚀 Processing {year}")
 
        job_id = generate_max_monthly_ndvi_evi(
            aoi_path,
            f"{year}-01-01",
            f"{year}-12-31"
        )
 
        print("Job submitted:", job_id)


        # download immediately after completion
        download_job(job_id, f"../../Inputs/Training_data_evi/{year}")
