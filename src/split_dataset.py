from pathlib import Path
import pandas as pd
import json
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "dataset" / "EuroSAT_MS"
SPLIT_PATH = ROOT / "dataset" / "splits"

SPLIT_PATH.mkdir(parents=True, exist_ok=True)

SEED = 42

# Identify classes
classes = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

class_to_idx = {
    name: idx
    for idx, name in enumerate(classes)
}

records = []

# Collect all image paths and labels
for class_name in classes:

    folder = DATASET_PATH / class_name

    for path in sorted(folder.glob("*.tif")):

        records.append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "class_name": class_name,
            "label": class_to_idx[class_name]
        })

df = pd.DataFrame(records)

assert len(df) == 27000
assert len(classes) == 10

# 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

# Divide temporary set equally
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

# Verify that splits do not overlap
train_paths = set(train_df["image_path"])
val_paths = set(val_df["image_path"])
test_paths = set(test_df["image_path"])

assert train_paths.isdisjoint(val_paths)
assert train_paths.isdisjoint(test_paths)
assert val_paths.isdisjoint(test_paths)

assert (
    len(train_df) + len(val_df) + len(test_df)
    == len(df)
)

# Save CSV files
train_df.to_csv(
    SPLIT_PATH / "train.csv", index=False
)

val_df.to_csv(
    SPLIT_PATH / "val.csv", index=False
)

test_df.to_csv(
    SPLIT_PATH / "test.csv", index=False
)

# Save class mapping
with open(SPLIT_PATH / "class_mapping.json", "w") as f:
    json.dump(class_to_idx, f, indent=4)

print("--- Dataset Split ---")
print("Random seed:", SEED)
print("Total images:", len(df))
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\n--- Class Mapping ---")
print(json.dumps(class_to_idx, indent=4))

# Compare class distribution
distribution = pd.DataFrame({
    "Total": df["class_name"].value_counts(),
    "Train": train_df["class_name"].value_counts(),
    "Validation": val_df["class_name"].value_counts(),
    "Test": test_df["class_name"].value_counts()
}).sort_index()

print("\n--- Class Distribution ---")
print(distribution)

print("\nDataset splitting successful.")
print("No duplicate paths across splits.")