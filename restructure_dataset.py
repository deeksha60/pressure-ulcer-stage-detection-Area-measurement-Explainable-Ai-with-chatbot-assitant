"""
Restructure the flat dataset into train/valid/test splits.

Source:  data/raw/dataset/stage_1, stage_2, stage_3, stage_4
Target:  data/raw/train/stage_1, ... stage_4
         data/raw/valid/stage_1, ... stage_4
         data/raw/test/stage_1,  ... stage_4

Split ratio: 80% train, 10% valid, 10% test
"""
import os
import shutil
import random

random.seed(42)

SRC_DIR = os.path.join("data", "raw", "dataset")
DST_DIR = os.path.join("data", "raw")

TRAIN_RATIO = 0.8
VALID_RATIO = 0.1
# TEST_RATIO = 0.1 (remainder)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def restructure():
    classes = sorted([d for d in os.listdir(SRC_DIR)
                      if os.path.isdir(os.path.join(SRC_DIR, d))])
    print(f"Found {len(classes)} classes: {classes}")

    for split in ["train", "valid", "test"]:
        for cls in classes:
            os.makedirs(os.path.join(DST_DIR, split, cls), exist_ok=True)

    total_copied = 0
    for cls in classes:
        cls_path = os.path.join(SRC_DIR, cls)
        images = [f for f in os.listdir(cls_path)
                  if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_valid = int(n * VALID_RATIO)

        splits = {
            "train": images[:n_train],
            "valid": images[n_train:n_train + n_valid],
            "test":  images[n_train + n_valid:]
        }

        for split, file_list in splits.items():
            for fname in file_list:
                src = os.path.join(cls_path, fname)
                dst = os.path.join(DST_DIR, split, cls, fname)
                shutil.copy2(src, dst)
                total_copied += 1

        print(f"  {cls}: {len(splits['train'])} train | {len(splits['valid'])} valid | {len(splits['test'])} test  (total {n})")

    print(f"\nDone! Copied {total_copied} images total.")

if __name__ == "__main__":
    restructure()
