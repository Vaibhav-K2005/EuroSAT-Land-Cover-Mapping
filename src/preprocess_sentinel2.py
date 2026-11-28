from pathlib import Path

import json
import numpy as np
import rasterio
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "dataset" / "sentinel2" / "raw"

OUTPUT_DIR = (
    ROOT / "dataset" / "sentinel2" / "processed"
)

BAND_ORDER = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A"
]

REFLECTANCE_SCALE = 10000.0

NODATA = -9999.0


def load_bands():

    files = list(RAW_DIR.rglob("*.tiff"))
    files += list(RAW_DIR.rglob("*.tif"))

    bands = []
    masks = []

    reference_grid = None
    metadata = None

    for band in BAND_ORDER:

        matches = [
            file for file in files
            if f"_{band}_" in file.name
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one file for {band}, "
                f"found {len(matches)}"
            )

        with rasterio.open(matches[0]) as src:

            grid = (
                src.width,
                src.height,
                src.crs,
                src.transform
            )

            if reference_grid is None:

                reference_grid = grid

                metadata = {
                    "crs": src.crs,
                    "transform": src.transform,
                    "resolution": src.res,
                    "width": src.width,
                    "height": src.height
                }

            elif grid != reference_grid:

                raise ValueError(
                    f"Spatial mismatch: {band}"
                )

            data = src.read(1).astype(np.float32)

            valid = src.read_masks(1) > 0

            # Use an explicit binary dataMask if available
            if src.count == 2:

                mask = src.read(2)

                if np.all(np.isin(mask, [0, 1])):
                    valid &= mask > 0

            bands.append(data)
            masks.append(valid)

            print("Loaded:", band)

    stack = np.stack(bands, axis=0)

    raster_valid = np.all(
        np.stack(masks, axis=0),
        axis=0
    )

    return stack, raster_valid, metadata


def create_valid_mask(stack, raster_valid):

    finite = np.all(
        np.isfinite(stack),
        axis=0
    )

    all_zero = np.all(
        stack == 0,
        axis=0
    )

    valid = (
        raster_valid
        & finite
        & ~all_zero
    )

    return valid


def save_geotiff(stack, valid, metadata):

    output_path = (
        OUTPUT_DIR / "ludhiana_multispectral.tif"
    )

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=stack.shape[1],
        width=stack.shape[2],
        count=len(BAND_ORDER),
        dtype="float32",
        crs=metadata["crs"],
        transform=metadata["transform"],
        nodata=NODATA,
        compress="deflate",
        tiled=True
    ) as dst:

        dst.write(stack)

        dst.write_mask(
            valid.astype(np.uint8) * 255
        )

        for index, band in enumerate(
            BAND_ORDER,
            start=1
        ):
            dst.set_band_description(index, band)

        dst.update_tags(
            acquisition_date="2026-10-18",
            product_type="Sentinel-2 L1C",
            reflectance_multiplier="10000",
            spatial_resampling="None"
        )

    return output_path


def save_preview(stack, valid):

    # RGB: B04, B03, B02

    rgb = stack[[3, 2, 1]].copy()

    for index in range(3):

        values = rgb[index][valid]

        low, high = np.percentile(
            values, [2, 98]
        )

        rgb[index] = np.clip(
            (rgb[index] - low)
            / max(high - low, 1e-6),
            0,
            1
        )

    rgb[:, ~valid] = 0

    rgb = np.moveaxis(rgb, 0, -1)

    plt.figure(figsize=(12, 10))

    plt.imshow(rgb)

    plt.title(
        "Ludhiana - Sentinel-2 RGB Preview\n"
        "18 October 2026 | Approx. 10 m Resolution"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rgb_preview.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    plt.imsave(
        OUTPUT_DIR / "valid_mask.png",
        valid,
        cmap="gray",
        vmin=0,
        vmax=1
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Sentinel-2 Preprocessing ---")

    stack, raster_valid, metadata = load_bands()

    print("\nOriginal shape:", stack.shape)

    print("CRS:", metadata["crs"])

    print(
        "Spatial resolution:",
        metadata["resolution"]
    )

    valid = create_valid_mask(
        stack,
        raster_valid
    )

    if not valid.any():
        raise ValueError("No valid pixels found.")

    print("\n--- Pixel Validity ---")

    print("Total pixels:", valid.size)
    print("Valid pixels:", int(valid.sum()))
    print("Invalid pixels:", int((~valid).sum()))

    print(
        "Valid coverage:",
        f"{valid.mean() * 100:.2f}%"
    )

    # Convert reflectance to EuroSAT-like scale

    stack *= REFLECTANCE_SCALE

    stack[:, ~valid] = NODATA

    print("\nReflectance conversion completed.")

    print("Spatial resampling: Not required")

    print("\n--- Processed Band Statistics ---")

    statistics = {}

    for index, band in enumerate(BAND_ORDER):

        values = stack[index][valid]

        statistics[band] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std())
        }

        print(
            f"{band:4s} | "
            f"Mean: {values.mean():9.2f} | "
            f"Std: {values.std():9.2f}"
        )

    output_path = save_geotiff(
        stack,
        valid,
        metadata
    )

    save_preview(stack, valid)

    info = {
        "acquisition_date": "2026-10-18",
        "product_type": "Sentinel-2 L1C",
        "band_order": BAND_ORDER,
        "shape": list(stack.shape),
        "resolution_m": list(
            metadata["resolution"]
        ),
        "crs": str(metadata["crs"]),
        "reflectance_multiplier":
            REFLECTANCE_SCALE,
        "spatial_resampling": False,
        "nodata": NODATA,
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "valid_coverage_percent":
            float(valid.mean() * 100),
        "mask_method":
            "Raster validity, finite values, "
            "all-band zero exclusion",
        "band_statistics": statistics
    }

    with open(
        OUTPUT_DIR / "preprocessing_info.json",
        "w"
    ) as file:

        json.dump(info, file, indent=4)

    print("\n--- Preprocessing Completed ---")

    print("Final shape:", stack.shape)

    print("Saved:", output_path)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()