"""
model.py — CNN model mimarileri
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    EfficientNetB3,
    EfficientNetB0,
    MobileNetV3Large,
    ResNet50V2,
)


def build_efficientnet_b3(num_classes: int, img_size: int = 224, learning_rate: float = 1e-3):
    """
    EfficientNetB3 tabanlı transfer learning modeli.
    Önerilen: En iyi doğruluk/hız dengesi.
    """
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="PlantDisease_EfficientNetB3")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model, base


def build_mobilenet(num_classes: int, img_size: int = 224, learning_rate: float = 1e-3):
    """
    MobileNetV3 tabanlı model.
    Önerilen: Hızlı inference, düşük bellek kullanımı.
    """
    base = MobileNetV3Large(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="PlantDisease_MobileNetV3")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model, base


def unfreeze_top_layers(base_model, n_layers: int = 30):
    """Fine-tuning için base model'in son N katmanını aç."""
    base_model.trainable = True
    for layer in base_model.layers[:-n_layers]:
        layer.trainable = False
    trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"Açık katman: {trainable}/{len(base_model.layers)}")
    return base_model


MODEL_REGISTRY = {
    "efficientnet_b3": build_efficientnet_b3,
    "mobilenet": build_mobilenet,
}
