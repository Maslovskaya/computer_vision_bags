import random
import shutil
from pathlib import Path

IMAGES_DIR = Path("dataset/images")
LABELS_DIR = Path("dataset/labels")

TRAIN_RATIO = 0.8

image_files = sorted(IMAGES_DIR.glob("*.jpg"))
random.seed(42)
random.shuffle(image_files)

split_index = int(len(image_files) * TRAIN_RATIO)
train_files = image_files[:split_index]
val_files = image_files[split_index:]

def move_split(files, split_name):
    images_target = IMAGES_DIR / split_name
    labels_target = LABELS_DIR / split_name
    images_target.mkdir(parents=True, exist_ok=True)
    labels_target.mkdir(parents=True, exist_ok=True)

    for image_path in files:
        label_path = LABELS_DIR / f"{image_path.stem}.txt"
        shutil.move(str(image_path), str(images_target / image_path.name))
        if label_path.exists():
            shutil.move(str(label_path), str(labels_target / label_path.name))

move_split(train_files, "train")
move_split(val_files, "val")

print("Train:", len(train_files), "Val:", len(val_files))