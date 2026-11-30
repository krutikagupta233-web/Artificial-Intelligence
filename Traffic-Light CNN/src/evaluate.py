import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.config import (
    RESULTS_DIR, METRICS_PATH, PREDICTIONS_PATH,
    NUM_CLASSES, CLASS_NAMES,
    PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH, LEGACY_MODEL_PATH
)
from src.data_loader import load_test_data


def evaluate_model(model_path=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    from tensorflow.keras.models import load_model

    if model_path is None:
        for path in [PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH, LEGACY_MODEL_PATH]:
            if os.path.exists(path):
                model_path = path
                break

    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError("No model found. Run: python main.py train")

    print(f"Loading model: {model_path}")
    model = load_model(model_path)

    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    img_size = (shape[1], shape[2])

    X_test, y_test = load_test_data(img_size=img_size)

    print("Generating predictions...")
    predictions = model.predict(X_test, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    classes_present = sorted(np.unique(y_test).tolist())
    y_bin = label_binarize(y_test, classes=list(range(NUM_CLASSES)))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in classes_present:
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], predictions[:, i])
        roc_auc[i] = float(roc_auc_score(y_bin[:, i], predictions[:, i]))

    macro_auc = float(roc_auc_score(y_bin, predictions, average="macro"))

    metrics = {
        "model_path": model_path,
        "accuracy": float(acc),
        "macro_auc": macro_auc,
        "per_class_auc": {str(k): v for k, v in roc_auc.items()},
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "fpr": {str(k): v.tolist() for k, v in fpr.items()},
        "tpr": {str(k): v.tolist() for k, v in tpr.items()},
        "classes": classes_present,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    pred_df = pd.DataFrame({
        "true_class": y_test,
        "true_name": [CLASS_NAMES.get(int(c), f"Class {c}") for c in y_test],
        "predicted_class": y_pred,
        "predicted_name": [CLASS_NAMES.get(int(c), f"Class {c}") for c in y_pred],
        "correct": y_test == y_pred,
        **{f"prob_class_{i}": predictions[:, i] for i in range(NUM_CLASSES)},
    })
    pred_df.to_csv(PREDICTIONS_PATH, index=False)

    print(f"\nTest Accuracy : {acc * 100:.2f}%")
    print(f"Macro AUC     : {macro_auc:.4f}")
    print(f"Metrics saved : {METRICS_PATH}")
    print(f"Predictions   : {PREDICTIONS_PATH}")

    return metrics                                                                                                          
