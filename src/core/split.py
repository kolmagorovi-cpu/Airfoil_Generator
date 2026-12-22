# Стандартные библиотеки Python
import json
import zipfile
from pathlib import Path
from tqdm import tqdm

# Стратифицированное разделение датасета
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "ML" / "datasets" / "xfoil dataset"
zip_path = DATASET_DIR / "dataset.zip"
SPLIT_PATH = Path(__file__).resolve().parents[2] / "data" / "split.json"


def read_profile(zip_archive, filename):
    with zip_archive.open(filename) as file:
        data = json.load(file) 
        name = data["name"]
        thickness = data["geometry"]["max_thickness"]
        thickness_x = data["geometry"]["max_thickness_x"]
    return {
    "name": name,
    "max_thickness": thickness,
    "max_thickness_x": thickness_x
            }

def group(profiles):
    groups = {i: [] for i in range(6)}
    for profile in profiles:
        thickness  = profile["max_thickness"]
        max_thickness_x = profile["max_thickness_x"]
        T = int(thickness >= 0.084) + int(thickness >= 0.149)
        X = int(max_thickness_x  >= 0.30)
        G = 2*T+X
        groups[G].append(profile["name"])
    return groups

def split_groups(groups, ratios=(0.8, 0.1, 0.1), random_state=42):
    names = []
    labels = []
    for group, profile_names in groups.items():
        names.extend(profile_names)
        labels.extend([group] * len(profile_names))
    train_names, temp_names, train_labels, temp_labels = train_test_split(
                                                    names,
                                                    labels,
                                                    test_size=1 - ratios[0],
                                                    stratify=labels,
                                                    random_state=random_state)
    test_ratio = ratios[2] / (ratios[1] + ratios[2])
    validation_names, test_names, validation_labels, test_labels = train_test_split(
                                                            temp_names,
                                                            temp_labels,
                                                            test_size=test_ratio,
                                                            stratify=temp_labels,
                                                            random_state=random_state
                                                        )
    
    result = {
        "train": [
            {"name": name, "group": group_id}
            for name, group_id in zip(train_names, train_labels)
        ],
        "validation": [
            {"name": name, "group": group_id}
            for name, group_id in zip(validation_names, validation_labels)
        ],
        "test": [
            {"name": name, "group": group_id}
            for name, group_id in zip(test_names, test_labels)
        ]
    }
    
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SPLIT_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    return result

def main():
    profiles = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        filenames = [
            name for name in archive.namelist()
            if name.lower().endswith(".json")
        ]

        for filename in tqdm(filenames, desc="Чтение профилей", unit="профиль"):
            profile = read_profile(archive, filename)
            profiles.append(profile)

    groups = group(profiles)
    result = split_groups(groups)

    print(f"Всего профилей: {len(profiles)}")
    for group_id, names in groups.items():
        print(f"Группа {group_id}: {len(names)}")

    for split_name, names in result.items():
        print(f"{split_name}: {len(names)}")

    print(f"Разделение сохранено: {SPLIT_PATH}")


if __name__ == "__main__":
    main()