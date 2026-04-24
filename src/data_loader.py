"""Data loading and preprocessing utilities."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from config.config import Config


class DataLoader:
    """Load solar panel datasets from directory or zip archive."""

    def __init__(self, config: Config):
        self.config = config

    def _extract_zip_if_available(self) -> Optional[Path]:
        """Extract zip dataset to processed directory if available."""
        zip_path = Path(self.config.DATA_ZIP_PATH)
        if not zip_path.exists():
            return None

        extract_dir = Path(self.config.EXTRACT_DIR)
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        return extract_dir

    def _resolve_data_directory(self) -> Path:
        """Resolve the dataset root directory containing class subfolders."""
        extracted_dir = self._extract_zip_if_available()
        kaggle_dir = self._download_kaggle_if_enabled()

        candidates = []
        if extracted_dir is not None:
            candidates.append(extracted_dir)
        if kaggle_dir is not None:
            candidates.append(kaggle_dir)
        candidates.append(Path(self.config.RAW_DATA_DIR))

        for candidate in candidates:
            if not candidate.exists():
                continue

            entries = [p for p in candidate.iterdir() if p.is_dir()]
            if not entries:
                continue

            if self._looks_like_class_directory(candidate):
                return candidate

            if len(entries) == 1 and self._looks_like_class_directory(entries[0]):
                return entries[0]

        if self.config.AUTO_CREATE_DEMO_DATASET:
            demo_dir = self._create_demo_dataset()
            return demo_dir

        raise FileNotFoundError(
            "Could not find dataset directory with class subfolders. "
            f"Checked: {[str(p) for p in candidates]}"
        )

    def _download_kaggle_if_enabled(self) -> Optional[Path]:
        """Download dataset from KaggleHub when enabled and local data is missing."""
        if not self.config.AUTO_DOWNLOAD_KAGGLE_DATASET:
            return None

        raw_data_dir = Path(self.config.RAW_DATA_DIR)
        if self._looks_like_class_directory(raw_data_dir):
            return None

        try:
            import kagglehub
        except Exception:
            return None

        try:
            dataset_path = Path(kagglehub.dataset_download(self.config.KAGGLE_DATASET_ID))
        except Exception as exc:
            print(f"[WARN] Kaggle dataset download failed: {exc}")
            return None

        expected_subdir = dataset_path / self.config.KAGGLE_EXPECTED_SUBDIR
        if expected_subdir.exists() and expected_subdir.is_dir() and self._looks_like_class_directory(expected_subdir):
            print(f"[INFO] Using Kaggle dataset at: {expected_subdir}")
            return expected_subdir

        if self._looks_like_class_directory(dataset_path):
            print(f"[INFO] Using Kaggle dataset at: {dataset_path}")
            return dataset_path

        return None

    def _create_demo_dataset(self) -> Path:
        """Create a synthetic multi-class dataset so the pipeline can run."""
        demo_root = Path(self.config.DEMO_DATA_DIR)
        demo_root.mkdir(parents=True, exist_ok=True)

        # Class-specific base colors make classes visually separable in demo mode.
        base_colors = [
            (220, 80, 60),
            (60, 180, 75),
            (90, 120, 180),
            (245, 130, 48),
            (145, 30, 180),
            (70, 240, 240),
        ]

        img_h = self.config.IMG_HEIGHT
        img_w = self.config.IMG_WIDTH
        rng = np.random.default_rng(self.config.RANDOM_SEED)

        for idx, class_name in enumerate(self.config.CLASS_NAMES):
            class_dir = demo_root / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            existing = list(class_dir.glob("*.png"))
            if len(existing) >= self.config.DEMO_IMAGES_PER_CLASS:
                continue

            color = np.array(base_colors[idx % len(base_colors)], dtype=np.uint8)
            for img_idx in range(self.config.DEMO_IMAGES_PER_CLASS):
                noise = rng.integers(0, 45, size=(img_h, img_w, 3), dtype=np.uint8)
                image = np.clip(color + noise, 0, 255).astype(np.uint8)

                # Add a simple deterministic stripe pattern per class.
                stripe_step = max(10, 30 - idx * 2)
                image[:, ::stripe_step, :] = np.clip(color + 25, 0, 255)

                Image.fromarray(image).save(class_dir / f"{class_name}_{img_idx:03d}.png")

        print(f"[INFO] Using auto-generated demo dataset at: {demo_root}")
        return demo_root

    @staticmethod
    def _looks_like_class_directory(path: Path) -> bool:
        """Return True if path contains image files in nested class folders."""
        class_dirs = [p for p in path.iterdir() if p.is_dir()]
        if len(class_dirs) < 2:
            return False

        supported_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
        for class_dir in class_dirs:
            image_count = sum(1 for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported_suffixes)
            if image_count == 0:
                return False
        return True

    def get_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, list[str], Path]:
        """Create train and validation datasets."""
        data_dir = self._resolve_data_directory()

        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=self.config.VALIDATION_SPLIT,
            subset="training",
            seed=self.config.RANDOM_SEED,
            image_size=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH),
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=self.config.VALIDATION_SPLIT,
            subset="validation",
            seed=self.config.RANDOM_SEED,
            image_size=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH),
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
        )

        class_names = train_ds.class_names

        autotune = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(buffer_size=autotune)
        val_ds = val_ds.prefetch(buffer_size=autotune)

        return train_ds, val_ds, class_names, data_dir
