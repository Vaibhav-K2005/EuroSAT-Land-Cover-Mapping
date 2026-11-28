from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

OUTPUT = RESULTS / "statistical_analysis"

SEED = 42
N_BOOTSTRAP = 1000
NUM_CLASSES = 10

EXPERIMENTS = {
    "A": "resnet18_rgb",
    "B": "resnet18_all",
    "C": "resnet18_no_re_nir",
    "D": "resnet18_no_swir",
    "E": "resnet18_surface_bands",
    "G": "resnet18_rgb_noise",
    "RGB_NIR": "resnet18_rgb_nir",
    "RGB_NIR_SWIR": "resnet18_rgb_nir_swir"
}

COMPARISONS = [
    ("A", "B"),
    ("B", "C"),
    ("B", "D"),
    ("B", "E"),
    ("A", "G"),
    ("A", "RGB_NIR"),
    ("RGB_NIR", "RGB_NIR_SWIR")
]

VEGETATION_CLASSES = [
    "AnnualCrop",
    "PermanentCrop",
    "Pasture",
    "HerbaceousVegetation"
]


def calculate_f1(y_true, y_pred):

    cm = np.bincount(
        NUM_CLASSES * y_true + y_pred,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    tp = np.diag(cm)

    denominator = (
        cm.sum(axis=0) + cm.sum(axis=1)
    )

    scores = np.divide(
        2.0 * tp,
        denominator,
        out=np.zeros(NUM_CLASSES),
        where=denominator != 0
    )

    return scores


def load_predictions():

    datasets = {}

    for arm, experiment in EXPERIMENTS.items():

        path = (
            RESULTS / experiment
            / "test_predictions.csv"
        )

        if not path.exists():

            print(f"Pending: {experiment}")
            continue

        df = pd.read_csv(path)

        df = df.sort_values(
            "image_path"
        ).reset_index(drop=True)

        assert not df["image_path"].duplicated().any()

        for column in ["label", "predicted_label"]:

            assert df[column].isin(
                range(NUM_CLASSES)
            ).all()

        datasets[arm] = df

        print(f"Loaded: {experiment}")

    if "A" not in datasets:

        raise RuntimeError(
            "RGB baseline predictions missing."
        )

    reference = datasets["A"]

    for arm, df in datasets.items():

        assert np.array_equal(
            reference["image_path"],
            df["image_path"]
        ), f"Image mismatch: {arm}"

        assert np.array_equal(
            reference["label"],
            df["label"]
        ), f"Label mismatch: {arm}"

        assert np.array_equal(
            reference["class_name"],
            df["class_name"]
        ), f"Class mismatch: {arm}"

    return datasets


def paired_bootstrap(
    y_true,
    pred_reference,
    pred_comparison
):

    rng = np.random.default_rng(SEED)

    n = len(y_true)

    observed = (
        calculate_f1(y_true, pred_comparison)
        - calculate_f1(y_true, pred_reference)
    )

    bootstrap_deltas = np.zeros(
        (N_BOOTSTRAP, NUM_CLASSES)
    )

    for i in range(N_BOOTSTRAP):

        indices = rng.integers(
            0, n, size=n
        )

        labels = y_true[indices]

        reference_f1 = calculate_f1(
            labels,
            pred_reference[indices]
        )

        comparison_f1 = calculate_f1(
            labels,
            pred_comparison[indices]
        )

        bootstrap_deltas[i] = (
            comparison_f1 - reference_f1
        )

    macro_deltas = bootstrap_deltas.mean(axis=1)

    lower, upper = np.percentile(
        macro_deltas, [2.5, 97.5]
    )

    return (
        observed,
        bootstrap_deltas,
        lower,
        upper
    )


def analyze_gain_concentration(
    datasets,
    y_true,
    class_names
):

    if "B" not in datasets:
        return

    rgb_f1 = calculate_f1(
        y_true,
        datasets["A"]["predicted_label"].to_numpy()
    )

    all_f1 = calculate_f1(
        y_true,
        datasets["B"]["predicted_label"].to_numpy()
    )

    gains = (all_f1 - rgb_f1) * 100

    df = pd.DataFrame({
        "class": class_names,
        "rgb_f1": rgb_f1,
        "all_bands_f1": all_f1,
        "gain_percentage_points": gains
    })

    df = df.sort_values(
        "gain_percentage_points",
        ascending=False
    )

    df.to_csv(
        OUTPUT / "classwise_f1_gains.csv",
        index=False
    )

    positive_gains = df[
        df["gain_percentage_points"] > 0
    ]

    total_gain = positive_gains[
        "gain_percentage_points"
    ].sum()

    top3_gain = positive_gains.head(3)[
        "gain_percentage_points"
    ].sum()

    concentration = (
        100 * top3_gain / total_gain
        if total_gain > 0
        else 0
    )

    vegetation = df[
        df["class"].isin(VEGETATION_CLASSES)
    ]

    vegetation_threshold = (
        vegetation["gain_percentage_points"] >= 2
    ).any()

    summary = pd.DataFrame([{
        "total_positive_gain_pp": total_gain,
        "top3_positive_gain_pp": top3_gain,
        "top3_gain_share_percent": concentration,
        "top3_share_at_least_50_percent":
            concentration >= 50,
        "vegetation_gain_at_least_2pp":
            bool(vegetation_threshold)
    }])

    summary.to_csv(
        OUTPUT / "gain_concentration.csv",
        index=False
    )

    print("\n--- Class-wise F1 Gains ---")
    print(df.round(4).to_string(index=False))

    print(
        f"\nTop 3 positive gain share: "
        f"{concentration:.2f}%"
    )

    print(
        "Vegetation gain >= 2 pp:",
        vegetation_threshold
    )

    colors = [
        "seagreen" if value >= 0 else "firebrick"
        for value in df["gain_percentage_points"]
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(
        df["class"],
        df["gain_percentage_points"],
        color=colors
    )

    plt.axhline(0, color="black")

    plt.ylabel("F1 gain (percentage points)")

    plt.title(
        "Class-wise F1 Gains: "
        "All Bands vs RGB"
    )

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "classwise_f1_gains.png",
        dpi=300
    )

    plt.close()


def main():

    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    print("\n--- Statistical Analysis ---")
    print("Random seed:", SEED)
    print("Bootstrap repetitions:", N_BOOTSTRAP)

    datasets = load_predictions()

    reference = datasets["A"]

    y_true = reference["label"].to_numpy()

    class_names = (
        reference[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")["class_name"]
        .tolist()
    )

    assert len(class_names) == NUM_CLASSES

    summary_rows = []
    classwise_rows = []

    for base, comparison in COMPARISONS:

        if (
            base not in datasets
            or comparison not in datasets
        ):
            continue

        print(
            f"\nAnalyzing {comparison} vs {base}"
        )

        pred_base = datasets[base][
            "predicted_label"
        ].to_numpy()

        pred_comparison = datasets[comparison][
            "predicted_label"
        ].to_numpy()

        observed, bootstrap, lower, upper = (
            paired_bootstrap(
                y_true,
                pred_base,
                pred_comparison
            )
        )

        macro_delta = observed.mean()

        excludes_zero = (
            lower > 0 or upper < 0
        )

        summary_rows.append({
            "reference": base,
            "comparison": comparison,
            "macro_f1_delta_pp":
                macro_delta * 100,
            "ci_lower_pp": lower * 100,
            "ci_upper_pp": upper * 100,
            "ci_excludes_zero": excludes_zero,
            "bootstrap_repetitions": N_BOOTSTRAP,
            "seed": SEED
        })

        print(
            f"Macro F1 change: "
            f"{macro_delta * 100:+.4f} pp"
        )

        print(
            f"95% CI: "
            f"[{lower * 100:.4f}, "
            f"{upper * 100:.4f}] pp"
        )

        print(
            "CI excludes zero:",
            excludes_zero
        )

        for i, class_name in enumerate(class_names):

            class_lower, class_upper = np.percentile(
                bootstrap[:, i],
                [2.5, 97.5]
            )

            classwise_rows.append({
                "reference": base,
                "comparison": comparison,
                "class": class_name,
                "f1_delta_pp": observed[i] * 100,
                "ci_lower_pp": class_lower * 100,
                "ci_upper_pp": class_upper * 100
            })

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT / "bootstrap_summary.csv",
        index=False
    )

    pd.DataFrame(classwise_rows).to_csv(
        OUTPUT / "classwise_bootstrap.csv",
        index=False
    )

    if not summary.empty:

        labels = (
            summary["comparison"]
            + " vs "
            + summary["reference"]
        )

        values = summary["macro_f1_delta_pp"]

        y = np.arange(len(summary))

        plt.figure(figsize=(11, 6))

        plt.hlines(
            y,
            summary["ci_lower_pp"],
            summary["ci_upper_pp"],
            color="steelblue",
            linewidth=2
        )

        plt.scatter(
            values,
            y,
            color="steelblue",
            zorder=3
        )

        plt.axvline(
            0,
            color="black",
            linestyle="--"
        )

        plt.yticks(y, labels)

        plt.xlabel(
            "Macro F1 change (percentage points)"
        )

        plt.title(
            "Paired Bootstrap: "
            "95% Confidence Intervals"
        )

        plt.grid(axis="x", alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            OUTPUT / "bootstrap_confidence_intervals.png",
            dpi=300
        )

        plt.close()

    analyze_gain_concentration(
        datasets,
        y_true,
        class_names
    )

    print("\nStatistical analysis completed.")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":
    main()