"""Inference utilities for trained VGG19 model."""

from __future__ import annotations

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf

from config.config import Config
from src.model import MODEL_CUSTOM_OBJECTS, build_vgg19_classifier


class Predictor:
    """Load a trained model and run single-image prediction."""

    def __init__(self, config: Config, class_names: list[str] | None = None):
        self.config = config
        self.class_names = class_names or config.CLASS_NAMES
        self.model = self._load_model()

    def _load_model(self):
        """Load the trained model or reconstruct it from weights if legacy deserialization fails."""
        model_path = self._resolve_model_path()
        try:
            return tf.keras.models.load_model(
                model_path,
                custom_objects=MODEL_CUSTOM_OBJECTS,
                compile=False,
            )
        except Exception:
            model = build_vgg19_classifier(self.config, num_classes=len(self.class_names))
            model.load_weights(model_path, by_name=True, skip_mismatch=True)
            return model

    def _resolve_model_path(self) -> Path:
        """Return the first trained model file that exists."""
        for candidate in getattr(self.config, "MODEL_CANDIDATES", [self.config.MODEL_PATH]):
            candidate_path = Path(candidate)
            if candidate_path.exists():
                return candidate_path

        raise FileNotFoundError(
            "No trained model file found. Expected one of: "
            + ", ".join(str(Path(candidate)) for candidate in getattr(self.config, "MODEL_CANDIDATES", [self.config.MODEL_PATH]))
        )

    def _load_and_prepare_image(self, image_path: str) -> tf.Tensor:
        """Load image and prepare batch tensor for inference."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = tf.keras.utils.load_img(path, target_size=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH))
        image_array = tf.keras.utils.img_to_array(image)
        image_batch = tf.expand_dims(image_array, axis=0)
        return image_batch

    def _bytes_to_batch(self, image_bytes: bytes) -> tf.Tensor:
        """Convert uploaded image bytes into a model-ready batch tensor."""
        image = tf.keras.utils.load_img(
            io.BytesIO(image_bytes),
            target_size=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH),
        )
        image_array = tf.keras.utils.img_to_array(image)
        return tf.expand_dims(image_array, axis=0)

    def _preprocess_batch(self, image_batch: tf.Tensor) -> tf.Tensor:
        """Apply VGG19 preprocessing before prediction."""
        return tf.keras.applications.vgg19.preprocess_input(tf.cast(image_batch, tf.float32))

    def predict(self, image_path: str):
        """Return predicted class label, probability, and full distribution."""
        image_batch = self._load_and_prepare_image(image_path)
        return self.predict_batch(image_batch)

    def predict_batch(self, image_batch: tf.Tensor):
        """Return prediction details for a prepared batch tensor."""
        logits = self.model.predict(self._preprocess_batch(image_batch), verbose=0)[0]
        probs = tf.nn.softmax(logits).numpy()
        pred_idx = int(np.argmax(probs))

        return {
            "class_index": pred_idx,
            "class_label": self.class_names[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": probs.tolist(),
        }

    def predict_image_bytes(self, image_bytes: bytes):
        """Return prediction details for uploaded image bytes."""
        return self.predict_batch(self._bytes_to_batch(image_bytes))


if __name__ == "__main__":
    cfg = Config()
    predictor = Predictor(cfg)
    print(predictor.predict("data/raw/sample.jpg"))
