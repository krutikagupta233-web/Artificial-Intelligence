import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.config import (
    DATA_DIR, TRAIN_CSV, TEST_CSV, NUM_CLASSES,
    TEST_SIZE, RANDOM_STATE
)


def load_images_from_csv(csv_path, data_dir=DATA_DIR, img_size=(64, 64)):
    df = pd.read_csv(csv_path)
    data, labels = [], []

    for _, row in df.iterrows():
        try:
            img_path = os.path.join(data_dir, row["Path"])
            img = Image.open(img_path).convert("RGB").resize(img_size)
            data.append(np.array(img))
            labels.append(int(row["ClassId"]))
        except Exception:
            pass

    X = np.array(data, dtype="float32") / 255.0
    y = np.array(labels)
    return X, y


def load_train_data(img_size=(64, 64)):
    print("Loading training data from Train.csv...")
    X, y = load_images_from_csv(TRAIN_CSV, img_size=img_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return (
        X_train, X_val,
        to_categorical(y_train, NUM_CLASSES),
        to_categorical(y_val, NUM_CLASSES),
        y_train, y_val,
    )


def load_test_data(img_size=(64, 64)):
    print("Loading test data from Test.csv...")
    return load_images_from_csv(TEST_CSV, img_size=img_size)


def get_augmentation():
    return ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.15,
        fill_mode="nearest",
    )
