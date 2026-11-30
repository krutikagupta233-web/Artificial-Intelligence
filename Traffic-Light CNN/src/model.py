from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPool2D, Dense, Flatten, Dropout,
    GlobalAveragePooling2D, BatchNormalization, Input,
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

from src.config import NUM_CLASSES, LEARNING_RATE, CUSTOM_CNN_IMG_SIZE, MOBILENET_IMG_SIZE


def build_custom_cnn(img_size=CUSTOM_CNN_IMG_SIZE, num_classes=NUM_CLASSES, lr=LEARNING_RATE):
    input_shape = (*img_size, 3)
    model = Sequential([
        Input(shape=input_shape),
        
        Conv2D(32, (5, 5), activation="relu"),
        Conv2D(32, (5, 5), activation="relu"),
        MaxPool2D((2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation="relu"),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPool2D((2, 2)),
        Dropout(0.25),

        Flatten(),
        
        Dense(256, activation="relu"),
        Dropout(0.5),

        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenet_model(img_size=MOBILENET_IMG_SIZE, num_classes=NUM_CLASSES, lr=LEARNING_RATE):
    input_shape = (*img_size, 3)
    base = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    base.trainable = False

    inputs = Input(shape=input_shape)
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_mobilenet(model, lr=1e-5):
    """Fine-tune the top layers of the MobileNetV2 base after initial training."""
    for layer in model.layers:
        if hasattr(layer, "layers"):
            for sub in layer.layers[-30:]:
                sub.trainable = True
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
