"""
data_utils.py — Veri hazırlama yardımcı fonksiyonları
"""

import shutil
from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def split_dataset(
    data_dir: Path,
    output_dir: Path,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
) -> Tuple[int, int, int]:
    """
    Veri setini train/val/test olarak ayır.

    Args:
        data_dir: PlantVillage ana dizini (her alt dizin bir sınıf)
        output_dir: Split'lerin kaydedileceği dizin
        val_split: Validasyon oranı
        test_split: Test oranı
        seed: Tekrarlanabilirlik için

    Returns:
        (train_count, val_count, test_count)
    """
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    splits = ["train", "val", "test"]

    for split in splits:
        for cls in classes:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}

    for cls in classes:
        imgs = (
            list((data_dir / cls).glob("*.jpg"))
            + list((data_dir / cls).glob("*.JPG"))
            + list((data_dir / cls).glob("*.png"))
            + list((data_dir / cls).glob("*.jpeg"))
        )

        train_imgs, temp = train_test_split(
            imgs, test_size=val_split + test_split, random_state=seed
        )
        val_imgs, test_imgs = train_test_split(
            temp, test_size=test_split / (val_split + test_split), random_state=seed
        )

        for img_list, split in [(train_imgs, "train"), (val_imgs, "val"), (test_imgs, "test")]:
            for f in img_list:
                shutil.copy(f, output_dir / split / cls / f.name)
            counts[split] += len(img_list)

    return counts["train"], counts["val"], counts["test"]


def get_data_generators(
    split_dir: Path,
    img_size: int = 224,
    batch_size: int = 32,
) -> Tuple:
    """
    Train / Val / Test ImageDataGenerator'ları oluştur.
    Train'de augmentation uygulanır, val/test'te sadece rescale.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(target_size=(img_size, img_size), batch_size=batch_size, class_mode="categorical")

    train_gen = train_datagen.flow_from_directory(
        split_dir / "train", shuffle=True, seed=42, **common
    )
    val_gen = val_test_datagen.flow_from_directory(
        split_dir / "val", shuffle=False, **common
    )
    test_gen = val_test_datagen.flow_from_directory(
        split_dir / "test", shuffle=False, **common
    )

    return train_gen, val_gen, test_gen


def parse_class_name(class_name: str) -> Tuple[str, str]:
    """
    PlantVillage sınıf adını bitki ve hastalığa ayır.
    Örnek: 'Tomato___Early_blight' → ('Tomato', 'Early blight')
    """
    if "___" in class_name:
        plant, disease = class_name.split("___", 1)
    else:
        plant, disease = class_name, "Unknown"
    return plant.replace("_", " "), disease.replace("_", " ")
