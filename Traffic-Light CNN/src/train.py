import os
import json

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from src.config import (
    MODELS_DIR, RESULTS_DIR, PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH,
    HISTORY_PATH, EPOCHS, BATCH_SIZE, CUSTOM_CNN_IMG_SIZE, MOBILENET_IMG_SIZE,
)
from src.data_loader import load_train_data, get_augmentation
from src.model import build_custom_cnn, build_mobilenet_model, unfreeze_mobilenet


def train(model_type="mobilenet", epochs=EPOCHS, batch_size=BATCH_SIZE, fine_tune=True):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if model_type == "mobilenet":
        img_size = MOBILENET_IMG_SIZE
        save_path = PRETRAINED_MODEL_PATH
        model = build_mobilenet_model(img_size=img_size)
        print("Using MobileNetV2 pretrained model")
    else:
        img_size = CUSTOM_CNN_IMG_SIZE
        save_path = CUSTOM_MODEL_PATH
        model = build_custom_cnn(img_size=img_size)
        print("Using Custom CNN model")

    model.summary()

    X_train, X_val, y_train, y_val, _, _ = load_train_data(img_size=img_size)
    aug = get_augmentation()

    callbacks = [
        ModelCheckpoint(save_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]

    print(f"\nPhase 1: Training with frozen base ({epochs} epochs)")
    history = model.fit(
        aug.flow(X_train, y_train, batch_size=batch_size),
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    all_history = {k: list(map(float, v)) for k, v in history.history.items()}

    if model_type == "mobilenet" and fine_tune:
        print("\nPhase 2: Fine-tuning top layers")
        model = unfreeze_mobilenet(model)
        ft_epochs = max(5, epochs // 3)
        ft_callbacks = [
            ModelCheckpoint(save_path, monitor="val_accuracy", save_best_only=True, verbose=1),
            EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ]
        history_ft = model.fit(
            aug.flow(X_train, y_train, batch_size=batch_size),
            epochs=ft_epochs,
            validation_data=(X_val, y_val),
            callbacks=ft_callbacks,
            verbose=1,
        )
        for k, v in history_ft.history.items():
            all_history[k] = all_history.get(k, []) + list(map(float, v))

    with open(HISTORY_PATH, "w") as f:
        json.dump(all_history, f, indent=2)

    print(f"\nModel saved  : {save_path}")
    print(f"History saved: {HISTORY_PATH}")
    return model, all_history
