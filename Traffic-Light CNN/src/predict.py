import os
import numpy as np
from PIL import Image

from src.config import (
    PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH, LEGACY_MODEL_PATH, CLASS_NAMES,
)


def load_prediction_model(model_path=None):
    from tensorflow.keras.models import load_model

    if model_path:
        return load_model(model_path)

    for path in [PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH, LEGACY_MODEL_PATH]:
        if os.path.exists(path):
            print(f"Loading model from: {path}")
            return load_model(path)

    raise FileNotFoundError("No trained model found. Run: python main.py train")


def preprocess_image(image_input, img_size=None):
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        img = Image.fromarray(np.uint8(image_input))

    img = img.convert("RGB")

    if img_size is None:
        img_size = (64, 64)

    img = img.resize(img_size)
    arr = np.array(img, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)


def get_model_input_size(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    return (shape[1], shape[2])


def predict_single(image_input, model=None, top_k=5):
    if model is None:
        model = load_prediction_model()

    img_size = get_model_input_size(model)
    arr = preprocess_image(image_input, img_size=img_size)
    probs = model.predict(arr, verbose=0)[0]

    top_indices = np.argsort(probs)[::-1][:top_k]
    return [
        {
            "class_id": int(idx),
            "class_name": CLASS_NAMES.get(int(idx), f"Class {idx}"),
            "confidence": float(probs[idx]),
        }
        for idx in top_indices
    ]


def predict_batch(image_paths, model=None):
    if model is None:
        model = load_prediction_model()

    results = []
    for path in image_paths:
        try:
            preds = predict_single(path, model=model)
            results.append({"path": path, "predictions": preds, "error": None})
        except Exception as e:
            results.append({"path": path, "predictions": None, "error": str(e)})

    return results
