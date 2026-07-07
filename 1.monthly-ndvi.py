#Required packages
import json
import openeo
from openeo.processes import array_interpolate_linear


def generate_max_monthly_ndvi(aoi_path, start_date, end_date):
    # Establishing connection to CDSE with openEO
    conn = openeo.connect("https://openeofed.dataspace.copernicus.eu").authenticate_oidc()

    # Load the given AOI must be in data folder
    with open(aoi_path) as f:
        aoi_geojson = json.load(f)

    # Load collections based on aoi and given spatial extend
    s2 = conn.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=aoi_geojson,
        temporal_extent=[start_date, end_date],
        bands=["B04", "B08", "SCL"]
       ) 

    # Scale red/NIR to 0–1 (integers to reflectivity)
    red = s2.band("B04") / 10000.0
    nir = s2.band("B08") / 10000.0
    scl = s2.band("SCL")

    # Mask clouds from the categorical SCL 3, 6, 8, 9, 10
    cloud_mask = (scl == 8) | (scl == 9) | (scl == 10) | (scl == 3)
    valid_mask = ~cloud_mask
    valid_mask_10m = valid_mask.resample_cube_spatial(red)

    # Apply mask
    red_masked = red.mask(valid_mask_10m)
    nir_masked = nir.mask(valid_mask_10m)

    # Compute NDVI add a tiny number to avoid division with 0
    ndvi_s2 = (nir_masked - red_masked) / (nir_masked + red_masked + 1e-6)
	
    # create 10-daily composites ---> .aggregate_temporal_period and apply linear interpolation ---> .apply_dimension to avoid gaps
    ndvi_s2 = ndvi_s2.aggregate_temporal_period("month", reducer="max")
    
    job = ndvi_s2.create_job(
        out_format="GTiff",
        title="max NDVI"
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

    for year in range(2025, 2026):
        print(f"\n🚀 Processing {year}")

        job_id = generate_max_monthly_ndvi(
            aoi_path,
            f"{year}-01-01",
            f"{year}-12-31"
        )

        print("Job submitted:", job_id)

        # download immediately after completion
        download_job(job_id, f"../../Outputs/images/{year}")
