"""Training pipeline for VGG19 transfer learning."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config.config import Config
from src.data_loader import DataLoader
from src.model import VGG19TransferModel
from src.utils import plot_confusion_matrix, plot_training_history


class Trainer:
    """Train and evaluate VGG19 transfer learning model."""

    def __init__(self, config: Config):
        self.config = config
        self.data_loader = DataLoader(config)
        self.class_names = None
        self.model = None

    def _callbacks(self):
        checkpoint_path = Path(self.config.MODEL_PATH)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        return [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                min_delta=self.config.EARLY_STOPPING_MIN_DELTA,
                patience=self.config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
        ]

    @staticmethod
    def _merge_histories(history_a, history_b):
        merged = {}
        keys = set(history_a.history.keys()) | set(history_b.history.keys())
        for key in keys:
            merged[key] = history_a.history.get(key, []) + history_b.history.get(key, [])

        class MergedHistory:
            history = merged

        return MergedHistory()

    def train(self):
        """Run two-stage transfer learning and return final model/history."""
        train_ds, val_ds, class_names, data_dir = self.data_loader.get_datasets()
        self.class_names = class_names

        initial_epochs = self.config.INITIAL_EPOCHS
        fine_tune_epochs = self.config.FINE_TUNE_EPOCHS
        demo_data_dir = Path(self.config.DEMO_DATA_DIR).resolve()
        if Path(data_dir).resolve() == demo_data_dir:
            initial_epochs = 2
            fine_tune_epochs = 1
            print("[INFO] Demo dataset detected. Running short smoke-test training (2 + 1 epochs).")

        print(f"Data directory: {data_dir}")
        print(f"Classes found ({len(class_names)}): {class_names}")

        model_builder = VGG19TransferModel(self.config, num_classes=len(class_names))
        self.model = model_builder.build()

        model_builder.compile_for_feature_extraction()
        print("\nStage 1: Training classifier head...")
        history_stage_1 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epochs,
            callbacks=self._callbacks(),
            verbose=1,
        )

        model_builder.unfreeze_for_fine_tuning()
        model_builder.compile_for_fine_tuning()

        print("\nStage 2: Fine-tuning VGG19 backbone...")
        history_stage_2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=self._callbacks(),
            verbose=1,
        )

        history = self._merge_histories(history_stage_1, history_stage_2)

        plot_training_history(
            history,
            save_path=str(Path(self.config.REPORTS_DIR) / "training_history.png"),
        )

        metrics = self.evaluate(val_ds)
        print(f"Validation accuracy: {metrics['accuracy'] * 100:.2f}%")

        history_df = pd.DataFrame(history.history)
        history_df.to_csv(Path(self.config.REPORTS_DIR) / "history.csv", index=False)

        return self.model, history, metrics

    def evaluate(self, val_ds):
        """Evaluate model and save confusion matrix/report."""
        y_true = []
        y_pred = []

        for images, labels in val_ds:
            logits = self.model.predict(images, verbose=0)
            predictions = np.argmax(logits, axis=1)
            y_true.extend(labels.numpy())
            y_pred.extend(predictions)

        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=self.class_names, digits=4)
        acc = accuracy_score(y_true, y_pred)

        plot_confusion_matrix(
            cm,
            class_names=self.class_names,
            save_path=str(Path(self.config.REPORTS_DIR) / "confusion_matrix.png"),
        )

        report_path = Path(self.config.REPORTS_DIR) / "classification_report.txt"
        report_path.write_text(report, encoding="utf-8")

        cm_df = pd.DataFrame(cm, index=self.class_names, columns=self.class_names)
        cm_df.to_csv(Path(self.config.REPORTS_DIR) / "confusion_matrix.csv")

        return {
            "accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report,
        }


if __name__ == "__main__":
    cfg = Config()
    trainer = Trainer(cfg)
    trainer.train()
