from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "dataset" / "sentinel2" / "raw"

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


def main():

    print("\n--- Sentinel-2 Dataset Inspection ---")

    files = list(RAW_DIR.rglob("*.tiff"))
    files += list(RAW_DIR.rglob("*.tif"))

    print("Total TIFF files:", len(files))

    reference_grid = None
    all_aligned = True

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

        file = matches[0]

        print("\n" + "=" * 60)
        print("Spectral band:", band)
        print("File:", file.name)

        with rasterio.open(file) as src:

            print("Width:", src.width)
            print("Height:", src.height)
            print("Channels:", src.count)
            print("Data types:", src.dtypes)
            print("CRS:", src.crs)
            print("Resolution:", src.res)
            print("NoData:", src.nodata)
            print("Bounds:", src.bounds)
            print("Descriptions:", src.descriptions)
            print("Scales:", src.scales)
            print("Offsets:", src.offsets)

            grid = (
                src.width,
                src.height,
                src.crs,
                src.transform
            )

            if reference_grid is None:
                reference_grid = grid

            elif grid != reference_grid:
                all_aligned = False

            data = src.read(1)

            valid = (
                np.isfinite(data)
                & (src.read_masks(1) > 0)
            )

            if src.count == 2:

                mask = src.read(2)

                print("\nSecond channel values:",
                      np.unique(mask)[:20])

                if np.all(
                    np.isin(mask, [0, 1])
                ):
                    valid &= mask > 0

                    print("Binary dataMask detected.")

                else:
                    print(
                        "Second channel requires inspection."
                    )

            values = data[valid]

            print("\n--- Spectral Statistics ---")
            print("Valid pixels:", values.size)

            print(
                "Valid coverage:",
                f"{valid.mean() * 100:.2f}%"
            )

            if values.size == 0:
                print("WARNING: No valid pixels.")
                continue

            print("Minimum:", float(values.min()))
            print("Maximum:", float(values.max()))
            print("Mean:", float(values.mean()))
            print("Std:", float(values.std()))

            print(
                "1st percentile:",
                float(np.percentile(values, 1))
            )

            print(
                "99th percentile:",
                float(np.percentile(values, 99))
            )

    print("\n" + "=" * 60)

    print("All bands spatially aligned:", all_aligned)

    print("Inspection completed.")


if __name__ == "__main__":
    main()