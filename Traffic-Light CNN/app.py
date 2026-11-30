import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

from src.config import (
    HISTORY_PATH, METRICS_PATH, PREDICTIONS_PATH,
    PRETRAINED_MODEL_PATH, CUSTOM_MODEL_PATH, LEGACY_MODEL_PATH,
    CLASS_NAMES, NUM_CLASSES,
)

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("🚦 Traffic Sign Recognition")
st.sidebar.markdown("GTSRB · 43 Classes · CNN + MobileNetV2")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Model Overview", "Training History", "ROC & AUC Analysis", "Confusion Matrix", "Predict Image"],
)

st.sidebar.divider()
st.sidebar.markdown("**Quick Start**")
st.sidebar.code(
    "python main.py train\npython main.py evaluate\npython main.py app",
    language="bash",
)


# ─── Helpers ────────────────────────────────────────────────────────────────
@st.cache_data
def load_history():
    if not os.path.exists(HISTORY_PATH):
        return None
    with open(HISTORY_PATH) as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_model_cached():
    from src.predict import load_prediction_model
    try:
        return load_prediction_model()
    except FileNotFoundError:
        return None


def model_status():
    for path, label in [
        (PRETRAINED_MODEL_PATH, "MobileNetV2 (fine-tuned)"),
        (CUSTOM_MODEL_PATH, "Custom CNN"),
        (LEGACY_MODEL_PATH, "Legacy CNN (h5)"),
    ]:
        if os.path.exists(path):
            return label, path
    return None, None


def missing_file_warning(name, cmd):
    st.warning(f"**{name} not found.** Run `{cmd}` first, then refresh.")


# ─── Page: Model Overview ────────────────────────────────────────────────────
if page == "Model Overview":
    st.title("Model Overview")

    label, path = model_status()
    metrics = load_metrics()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Model", label or "Not trained")
    with col2:
        st.metric("Classes", NUM_CLASSES)
    with col3:
        acc = f"{metrics['accuracy']*100:.2f}%" if metrics else "—"
        st.metric("Test Accuracy", acc)
    with col4:
        auc = f"{metrics['macro_auc']:.4f}" if metrics else "—"
        st.metric("Macro AUC", auc)

    st.divider()

    if label and path:
        st.success(f"Active model: **{label}**  \n`{path}`")
    else:
        st.error("No trained model found.")
        st.info("Run `python main.py train --model mobilenet` to train.")

    if metrics:
        st.subheader("Per-Class AUC (Top 10 & Bottom 10)")
        auc_data = {
            int(k): v for k, v in metrics["per_class_auc"].items()
        }
        auc_df = pd.DataFrame(
            [{"Class": CLASS_NAMES.get(k, f"Class {k}"), "AUC": v, "ID": k}
             for k, v in auc_data.items()]
        ).sort_values("AUC", ascending=False)

        top10 = pd.concat([auc_df.head(10), auc_df.tail(10)]).drop_duplicates()
        fig = px.bar(
            top10, x="AUC", y="Class", orientation="h", color="AUC",
            color_continuous_scale="RdYlGn", range_color=[0.9, 1.0],
            title="Top 10 & Bottom 10 Classes by AUC",
        )
        fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    if metrics:
        report = metrics.get("classification_report", {})
        rows = []
        for k, v in report.items():
            if isinstance(v, dict):
                rows.append({
                    "Class": CLASS_NAMES.get(int(k), k) if k.isdigit() else k,
                    "Precision": round(v.get("precision", 0), 3),
                    "Recall": round(v.get("recall", 0), 3),
                    "F1-Score": round(v.get("f1-score", 0), 3),
                    "Support": int(v.get("support", 0)),
                })
        if rows:
            st.subheader("Classification Report")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, height=400)


# ─── Page: Training History ──────────────────────────────────────────────────
elif page == "Training History":
    st.title("Training History")

    history = load_history()
    if not history:
        missing_file_warning("Training history", "python main.py train")
        st.stop()

    epochs = list(range(1, len(history["accuracy"]) + 1))

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(x=epochs, y=history["accuracy"], name="Train Accuracy", line=dict(color="#2196F3", width=2)))
    fig_acc.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], name="Val Accuracy", line=dict(color="#4CAF50", width=2, dash="dash")))
    fig_acc.update_layout(
        title="Accuracy over Epochs",
        xaxis_title="Epoch", yaxis_title="Accuracy",
        legend=dict(x=0.7, y=0.1), height=380,
    )

    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=epochs, y=history["loss"], name="Train Loss", line=dict(color="#F44336", width=2)))
    fig_loss.add_trace(go.Scatter(x=epochs, y=history["val_loss"], name="Val Loss", line=dict(color="#FF9800", width=2, dash="dash")))
    fig_loss.update_layout(
        title="Loss over Epochs",
        xaxis_title="Epoch", yaxis_title="Loss",
        legend=dict(x=0.7, y=0.8), height=380,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_acc, use_container_width=True)
    with col2:
        st.plotly_chart(fig_loss, use_container_width=True)

    best_epoch = int(np.argmax(history["val_accuracy"])) + 1
    best_acc = max(history["val_accuracy"])
    best_loss = min(history["val_loss"])

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Best Val Accuracy", f"{best_acc*100:.2f}%", f"Epoch {best_epoch}")
    c2.metric("Best Val Loss", f"{best_loss:.4f}")
    c3.metric("Total Epochs", len(epochs))


# ─── Page: ROC & AUC Analysis ────────────────────────────────────────────────
elif page == "ROC & AUC Analysis":
    st.title("ROC & AUC Analysis")
    st.markdown("One-vs-Rest multiclass ROC curves.")

    metrics = load_metrics()
    if not metrics:
        missing_file_warning("Evaluation metrics", "python main.py evaluate")
        st.stop()

    classes_present = [int(c) for c in metrics.get("classes", range(NUM_CLASSES))]
    auc_data = {int(k): v for k, v in metrics["per_class_auc"].items()}
    fpr_data = {int(k): v for k, v in metrics["fpr"].items()}
    tpr_data = {int(k): v for k, v in metrics["tpr"].items()}

    st.metric("Macro AUC (OvR)", f"{metrics['macro_auc']:.4f}")
    st.divider()

    st.subheader("AUC per Class")
    auc_df = pd.DataFrame([
        {"Class ID": k, "Class Name": CLASS_NAMES.get(k, f"Class {k}"), "AUC": auc_data.get(k, 0)}
        for k in classes_present
    ]).sort_values("AUC", ascending=False)

    fig_bar = px.bar(
        auc_df, x="AUC", y="Class Name", orientation="h", color="AUC",
        color_continuous_scale="RdYlGn", range_color=[0.85, 1.0],
        title="AUC Score by Class",
    )
    fig_bar.update_layout(height=900, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.subheader("ROC Curves")

    class_options = {f"[{k}] {CLASS_NAMES.get(k, f'Class {k}')}": k for k in classes_present}
    selected_labels = st.multiselect(
        "Select classes to plot (default: 10 lowest AUC)",
        options=list(class_options.keys()),
        default=list(class_options.keys())[:10],
    )

    selected_ids = [class_options[l] for l in selected_labels] if selected_labels else list(class_options.values())[:10]

    fig_roc = go.Figure()
    fig_roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))

    for cid in selected_ids:
        if cid in fpr_data and cid in tpr_data:
            auc_val = auc_data.get(cid, 0)
            fig_roc.add_trace(go.Scatter(
                x=fpr_data[cid], y=tpr_data[cid],
                name=f"[{cid}] {CLASS_NAMES.get(cid, '')} (AUC={auc_val:.3f})",
                mode="lines",
            ))

    fig_roc.update_layout(
        title="ROC Curves (One-vs-Rest)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=600,
        legend=dict(x=1.01, y=1, font=dict(size=10)),
    )
    st.plotly_chart(fig_roc, use_container_width=True)


# ─── Page: Confusion Matrix ──────────────────────────────────────────────────
elif page == "Confusion Matrix":
    st.title("Confusion Matrix")

    metrics = load_metrics()
    if not metrics:
        missing_file_warning("Evaluation metrics", "python main.py evaluate")
        st.stop()

    cm = np.array(metrics["confusion_matrix"])
    classes_present = [int(c) for c in metrics.get("classes", range(NUM_CLASSES))]
    labels = [f"{c}: {CLASS_NAMES.get(c, '')[:20]}" for c in classes_present]

    view = st.radio("Normalize", ["Raw counts", "Normalized (%)"], horizontal=True)
    if view == "Normalized (%)":
        cm_display = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100
        fmt = ".1f"
        color_label = "Recall (%)"
    else:
        cm_display = cm
        fmt = "d"
        color_label = "Count"

    fig = px.imshow(
        cm_display,
        x=labels, y=labels,
        color_continuous_scale="Blues",
        labels={"color": color_label},
        title="Confusion Matrix",
    )
    fig.update_layout(
        height=800,
        xaxis={"side": "bottom", "tickangle": -45, "tickfont": {"size": 8}},
        yaxis={"tickfont": {"size": 8}},
    )
    st.plotly_chart(fig, use_container_width=True)

    if os.path.exists(PREDICTIONS_PATH):
        st.divider()
        st.subheader("Misclassified Examples")
        pred_df = pd.read_csv(PREDICTIONS_PATH)
        wrong = pred_df[~pred_df["correct"]]
        st.markdown(f"**{len(wrong)} misclassified** out of {len(pred_df)} test samples.")

        wrong_summary = (
            wrong.groupby(["true_name", "predicted_name"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(20)
        )
        st.dataframe(wrong_summary, use_container_width=True)


# ─── Page: Predict Image ────────────────────────────────────────────────────
elif page == "Predict Image":
    st.title("Predict Traffic Sign")

    model = load_model_cached()
    if model is None:
        st.error("No trained model found.")
        st.info("Run `python main.py train` to train the model first.")
        st.stop()

    st.success("Model loaded. Upload a traffic sign image to classify it.")
    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "ppm", "bmp"])

    if uploaded:
        img = Image.open(uploaded)
        col1, col2 = st.columns([1, 2])

        with col1:
            st.image(img, caption="Uploaded image", use_container_width=True)

        with col2:
            from src.predict import predict_single
            with st.spinner("Classifying..."):
                results = predict_single(img, model=model, top_k=5)

            top = results[0]
            st.markdown(f"### Prediction: **{top['class_name']}**")
            st.markdown(f"Class ID: `{top['class_id']}`  |  Confidence: `{top['confidence']*100:.2f}%`")
            st.divider()

            st.markdown("**Top 5 Predictions**")
            for r in results:
                label = f"[{r['class_id']}] {r['class_name']}"
                st.progress(r["confidence"], text=f"{label}  —  {r['confidence']*100:.2f}%")

        st.divider()
        st.subheader("Full Probability Distribution")
        from src.predict import get_model_input_size, preprocess_image
        img_size = get_model_input_size(model)
        arr = preprocess_image(img, img_size=img_size)
        all_probs = model.predict(arr, verbose=0)[0]

        prob_df = pd.DataFrame({
            "Class": [CLASS_NAMES.get(i, f"Class {i}") for i in range(NUM_CLASSES)],
            "Class ID": list(range(NUM_CLASSES)),
            "Probability": all_probs,
        }).sort_values("Probability", ascending=False)

        fig = px.bar(
            prob_df.head(15), x="Probability", y="Class", orientation="h",
            color="Probability", color_continuous_scale="Blues",
            title="Top 15 Class Probabilities",
        )
        fig.update_layout(height=450, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
