from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results" / "comparison"

df = pd.read_csv(
    OUTPUT / "experiment_comparison.csv"
)

LABELS = {
    "baseline_cnn_rgb": "CNN RGB",
    "baseline_cnn_all": "CNN 13 Bands",
    "resnet18_rgb": "ResNet RGB",
    "resnet18_rgb_nir": "ResNet RGB+NIR",
    "resnet18_rgb_nir_swir": "ResNet RGB+NIR+SWIR",
    "resnet18_surface_bands": "ResNet 10 Bands",
    "resnet18_all": "ResNet 13 Bands",
    "resnet18_no_re_nir": "ResNet No RE/NIR",
    "resnet18_no_swir": "ResNet No SWIR",
    "resnet18_rgb_noise": "ResNet RGB+Noise"
}

df["Label"] = df["Experiment"].map(LABELS)
if df["Label"].isna().any():
    raise ValueError("Unknown experiment in comparison CSV")

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11
})


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# 1. Overall accuracy comparison

plt.figure(figsize=(16, 7))

ax = sns.barplot(
    data=df,
    x="Label",
    y="Test Accuracy (%)",
    hue="Architecture",
    dodge=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

plt.ylim(0, 105)
plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.title("Test Accuracy Across All Experiments")

save_plot("accuracy_comparison.png")


# 2. Macro F1 comparison

plt.figure(figsize=(16, 7))

ax = sns.barplot(
    data=df,
    x="Label",
    y="Test Macro F1",
    hue="Architecture",
    dodge=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.4f", padding=3)

plt.ylim(0, 1.05)
plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.title("Macro F1 Across All Experiments")

save_plot("macro_f1_comparison.png")


# 3. Spectral band ablation

resnet = df[df["Architecture"] == "resnet18"].copy()
resnet["Configuration"] = resnet["Label"].str.replace("ResNet ", "", regex=False)

plt.figure(figsize=(14, 6))
ax = plt.gca()
x = list(range(len(resnet)))
width = 0.36
accuracy = ax.bar([i - width / 2 for i in x],
                  resnet["Test Accuracy (%)"], width, label="Accuracy")
f1 = ax.bar([i + width / 2 for i in x],
            resnet["Test Macro F1"] * 100, width, label="Macro F1")
ax.bar_label(accuracy, fmt="%.2f", padding=3, fontsize=8)
ax.bar_label(f1, fmt="%.2f", padding=3, fontsize=8)
ax.set_xticks(x, resnet["Configuration"], rotation=25, ha="right")
ax.set_ylim(0, 108)
ax.set_xlabel("Input configuration")
ax.set_ylabel("Performance (%)")
ax.set_title("ResNet18 Spectral Ablations and Noise Control")
ax.legend()

save_plot("spectral_ablation.png")


# 4. Incorrect predictions

plt.figure(figsize=(16, 7))

ax = sns.barplot(
    data=df,
    x="Label",
    y="Incorrect Predictions",
    hue="Architecture",
    dodge=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%d", padding=3)

plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.title("Number of Misclassified Test Images")

save_plot("error_comparison.png")


# 5. Accuracy vs model complexity

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Parameters",
    y="Test Accuracy (%)",
    hue="Architecture",
    s=130
)

plt.xscale("log")
plt.xlabel("Model Parameters (Log Scale)")
plt.title("Accuracy vs Model Complexity")

save_plot("accuracy_vs_parameters.png")


# 6. Inference time comparison

plt.figure(figsize=(16, 7))

ax = sns.barplot(
    data=df,
    x="Label",
    y="Inference (ms/image)",
    hue="Architecture",
    dodge=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.title("Inference Time Comparison")

save_plot("inference_comparison.png")


# 7. Training time comparison

plt.figure(figsize=(16, 7))

ax = sns.barplot(
    data=df,
    x="Label",
    y="Epoch Time Sum (min)",
    hue="Architecture",
    dodge=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", padding=3)

plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.title("Training Epoch Time Comparison")

save_plot("training_time_comparison.png")


# 8. Class-wise F1 heatmap

class_scores = {}

for experiment in df["Experiment"]:

    label = LABELS[experiment]

    report = pd.read_csv(
        ROOT / "results"
        / experiment
        / "classification_report.csv",
        index_col=0
    )

    report = report.drop(
        index=[
            "accuracy",
            "macro avg",
            "weighted avg"
        ],
        errors="ignore"
    )

    class_scores[label] = report["f1-score"]

heatmap_df = pd.DataFrame(class_scores)

heatmap_df.to_csv(
    OUTPUT / "classwise_f1_comparison.csv"
)

plt.figure(figsize=(18, 8))

sns.heatmap(
    heatmap_df * 100,
    annot=True,
    fmt=".2f",
    cmap="YlGn",
    vmin=85,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "F1 Score (%)"}
)

plt.xticks(rotation=30, ha="right")
plt.ylabel("Land-Cover Class")
plt.title("Class-wise F1 Across All Experiments")

save_plot("classwise_f1_heatmap.png")


print("\nAll comparison plots generated.")
print("Output directory:", OUTPUT)