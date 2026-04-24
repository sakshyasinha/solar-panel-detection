"""VGG19 transfer learning model definition."""

from __future__ import annotations

import tensorflow as tf

from config.config import Config


@tf.keras.utils.register_keras_serializable(package="solar_panel_detection")
class GetItem(tf.keras.layers.Layer):
    """Legacy Keras slicing op used in the saved preprocessing graph."""

    def call(self, inputs, item):
        return inputs[item]


@tf.keras.utils.register_keras_serializable(package="solar_panel_detection")
class Stack(tf.keras.layers.Layer):
    """Legacy Keras stack op used in the saved preprocessing graph."""

    def __init__(self, axis=-1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs, axis=-1):
        return tf.stack(inputs, axis=self.axis if axis == -1 else axis)

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis})
        return config


MODEL_CUSTOM_OBJECTS = {
    "GetItem": GetItem,
    "Stack": Stack,
}


def build_vgg19_classifier(config: Config, num_classes: int) -> tf.keras.Model:
    """Build a clean VGG19 classifier architecture for inference or future retraining."""
    base_model = tf.keras.applications.VGG19(
        include_top=False,
        weights="imagenet",
        input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes)(x)

    return tf.keras.Model(inputs, outputs, name="vgg19_classifier")


class VGG19TransferModel:
    """Build and fine-tune a VGG19-based classifier."""

    def __init__(self, config: Config, num_classes: int):
        self.config = config
        self.num_classes = num_classes
        self.base_model = None
        self.model = None

    def build(self) -> tf.keras.Model:
        """Build feature extraction model with frozen VGG19 backbone."""
        self.base_model = tf.keras.applications.VGG19(
            include_top=False,
            weights="imagenet",
            input_shape=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH, self.config.IMG_CHANNELS),
        )
        self.base_model.trainable = False

        inputs = tf.keras.Input(shape=(self.config.IMG_HEIGHT, self.config.IMG_WIDTH, self.config.IMG_CHANNELS))
        x = tf.keras.applications.vgg19.preprocess_input(inputs)
        x = self.base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(self.num_classes)(x)

        self.model = tf.keras.Model(inputs, outputs, name="vgg19_transfer_model")
        return self.model

    def compile_for_feature_extraction(self) -> None:
        """Compile model for first-stage training."""
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(self.config.LEARNING_RATE),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )

    def unfreeze_for_fine_tuning(self) -> None:
        """Unfreeze the backbone for second-stage fine-tuning."""
        self.base_model.trainable = True
        for layer in self.base_model.layers[: self.config.FINE_TUNE_AT_LAYER]:
            layer.trainable = False

    def compile_for_fine_tuning(self) -> None:
        """Compile model for second-stage fine-tuning."""
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(self.config.FINE_TUNE_LEARNING_RATE),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
