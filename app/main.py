from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.imaging import decode_image, is_plausible_mri
from utils.model import CLASS_NAMES, MODEL_PATH, gradcam, load_model, predict
from utils.reporting import create_analysis_pdf

REPORT_DIR = ROOT / "reports"
METRICS_PATH = REPORT_DIR / "classification_report.json"
CONFUSION_PATH = REPORT_DIR / "confusion_matrix.png"

st.set_page_config(page_title="NeuroVista | MRI Analysis", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root {--navy:#12253b;--teal:#147d78;--mint:#e8f5f2;--ink:#213347;--muted:#64758a;--line:#dce5eb;--canvas:#f4f7fa}
.stApp {background:var(--canvas);color:var(--ink);font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
h1,h2,h3 {font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif!important;color:var(--navy)}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#11263d 0%,#16374c 100%)}
[data-testid="stSidebar"] * {color:#f0f7fb}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.2rem 0}
[data-testid="stSidebar"] hr {border-color:#315066}
[data-testid="stMetric"] {background:white;padding:1rem 1.1rem;border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 16px #142b3b0b}
[data-testid="stMetricLabel"] {color:var(--muted)}
.hero {background:radial-gradient(circle at 84% 10%,#2c9e91 0%,transparent 30%),linear-gradient(120deg,#102a43,#17576a);padding:2rem 2.2rem;border-radius:20px;color:white;margin:.2rem 0 1.3rem;box-shadow:0 12px 30px #0d344024}
.hero h1 {color:white!important;margin:0 0 .35rem;font-size:2.15rem}
.hero p {color:#d5e9ef;margin:0;font-size:1.02rem}
.eyebrow {text-transform:uppercase;letter-spacing:.12em;font-size:.72rem;font-weight:700;color:#b8e4df;margin-bottom:.55rem}
.section-card {background:white;border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.25rem;margin:.25rem 0 .9rem}
.small-muted {color:var(--muted);font-size:.88rem}
.status-pill {background:#dff3ed;color:#17684f;border-radius:99px;padding:.32rem .65rem;font-size:.8rem;font-weight:700;display:inline-block}
.medical-note {background:#fff8e9;border:1px solid #f1d89b;border-radius:12px;padding:.8rem 1rem;color:#664c12;font-size:.9rem}
.stButton button[kind="primary"] {background:#147d78;border-color:#147d78;border-radius:10px;font-weight:700}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)

INFORMATION = {
    "Glioma": "Gliomas are tumours that arise from glial cells in the brain or spinal cord. Their behavior varies widely and requires specialist diagnosis.",
    "Meningioma": "Meningiomas develop from the membranes surrounding the brain and spinal cord. Many grow slowly, but clinical assessment determines their significance.",
    "Pituitary": "Pituitary tumours arise in or around the pituitary gland. Assessment may include imaging, hormone testing, and specialist review.",
    "No Tumour": "The model's closest class is No Tumour. This result does not rule out disease or other abnormalities and is not a radiology interpretation.",
}
DISCLAIMER = ("Educational demonstration only. This system is not a medical device or diagnostic service. "
              "Model outputs cannot rule in or rule out disease. Consult a qualified medical professional.")


@st.cache_resource(show_spinner="Loading local EfficientNetB0 model…")
def get_model():
    return load_model()


def hero(kicker: str, title: str, subtitle: str):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def medical_notice():
    st.markdown(f'<div class="medical-note"><b>Medical disclaimer</b> &nbsp; {DISCLAIMER}</div>', unsafe_allow_html=True)


def page_home():
    hero("NeuroVista · Medical AI Demonstration", "Brain MRI Analysis", "A transparent, educational look at image classification and model explainability.")
    model_ready = MODEL_PATH.is_file()
    metrics_ready = METRICS_PATH.is_file() and CONFUSION_PATH.is_file()
    c1, c2, c3 = st.columns(3)
    c1.metric("Classification groups", "4")
    c2.metric("Model backbone", "EfficientNetB0")
    c3.metric("Checkpoint", "Ready" if model_ready else "Missing")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("### Project overview")
        st.write("This college project uses transfer learning to classify uploaded MRI images into the labels used by its training dataset. A Grad-CAM overlay offers a coarse view of image regions that influenced the selected class score.")
        st.markdown("### Workflow")
        st.markdown("**01 · Validate**  Check file type, dimensions, and basic image quality.  \n**02 · Classify**  Run the trained EfficientNetB0 classifier.  \n**03 · Explain**  Generate a class-specific Grad-CAM overlay.  \n**04 · Review**  Show model scores, limitations, and a downloadable report.")
    with right:
        st.markdown("### Project status")
        st.markdown(f'<div class="section-card"><span class="status-pill">{"Model loaded locally" if model_ready else "Checkpoint missing"}</span><p class="small-muted" style="margin-top:.8rem">No prediction is shown unless a real trained checkpoint is present.</p><span class="small-muted">Evaluation artifacts: {"available" if metrics_ready else "not found"}</span></div>', unsafe_allow_html=True)
        st.markdown("### Objectives")
        st.markdown("- Demonstrate a four-class transfer-learning workflow.\n- Show actual model output scores.\n- Explain model influence with Grad-CAM.\n- Keep medical limitations visible.")
    st.markdown("### Dataset categories")
    cards = st.columns(4)
    for card, name in zip(cards, CLASS_NAMES):
        with card:
            st.markdown(f'<div class="section-card"><b>{name}</b><p class="small-muted">{INFORMATION[name]}</p></div>', unsafe_allow_html=True)
    st.info("Grad-CAM is a coarse model explanation. It is not tumour segmentation and does not identify tumour boundaries.")
    medical_notice()


def make_overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    heat = cv2.resize(cam, image.size, interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    original = np.asarray(image, dtype=np.float32) / 255
    return Image.fromarray(np.uint8(np.clip(0.58 * original + 0.42 * color, 0, 1) * 255))


def render_analysis(result: dict):
    label = result["label"]
    confidence = result["confidence"]
    scores = result["scores"]
    st.markdown("### Analysis report")
    first, second, third = st.columns([1.2, 1, 1])
    first.metric("Predicted category", label)
    second.metric("Model confidence", f"{confidence:.1%}")
    third.metric("Score margin", f"{result['margin']:.1%}")
    if confidence < 0.60 or result["margin"] < 0.15:
        st.warning("Uncertain model output: the top score is low or close to another class. Treat this result as indeterminate.")
    else:
        st.info("This is a model classification score, not a clinically calibrated probability or diagnosis.")
    original_col, overlay_col = st.columns(2)
    original_col.image(result["image"], caption="Original uploaded image", width="stretch")
    overlay_col.image(result["overlay"], caption="Grad-CAM overlay · model influence, not segmentation", width="stretch")
    st.markdown(f"**Visual explanation:** warmer regions indicate image features that contributed more to the {label} class score. The heatmap is coarse and is not a tumour boundary.")
    st.markdown(f"**General information:** {INFORMATION[label]}")
    st.markdown("**General precautions:** Do not use this output to make treatment decisions. A low score or 'No Tumour' result cannot exclude disease. Protect patient privacy when handling images.")
    st.markdown("**Recommended next step:** Consult a qualified medical professional or radiologist for interpretation of medical imaging.")
    with st.expander("All class scores"):
        st.dataframe({"Category": CLASS_NAMES, "Model score": [float(value) for value in scores]}, hide_index=True, width="stretch")
    pdf = create_analysis_pdf(result)
    st.download_button("Download analysis report (PDF)", data=pdf,
                       file_name="brain_mri_analysis_report.pdf", mime="application/pdf", type="primary")


def page_analysis():
    hero("Secure local analysis", "MRI Analysis", "Upload one JPG, JPEG, or PNG image to see the model output and its visual explanation.")
    uploaded = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"], accept_multiple_files=False,
                                help="The image is processed by the local model in this application.")
    if uploaded is None:
        st.markdown('<div class="section-card"><b>Getting started</b><p class="small-muted">Choose a scan image to inspect its dimensions and image quality before analysis.</p></div>', unsafe_allow_html=True)
        medical_notice()
        return
    try:
        uploaded_bytes = uploaded.getvalue()
        upload_digest = hashlib.sha256(uploaded_bytes).hexdigest()
        image, batch = decode_image(uploaded_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(f"Image dimensions: {image.width} × {image.height} px · File type: {uploaded.type or 'image'}")
    plausible, reason = is_plausible_mri(image)
    if not plausible:
        st.warning(f"Image quality check: {reason} This check cannot confirm that an upload is an MRI.")
    model = get_model()
    if model is None:
        st.error("No trained model checkpoint is available. Predictions are disabled.")
        st.caption(f"Expected checkpoint: {MODEL_PATH}")
        return
    if st.button("Analyze MRI", type="primary", disabled=not plausible):
        with st.spinner("Running classifier and generating Grad-CAM…"):
            try:
                index, confidence, scores = predict(model, batch)
                cam = gradcam(model, batch, index)
                margin = float(confidence - np.partition(scores, -2)[-2])
                st.session_state.analysis_result = {
                    "image": image.copy(), "overlay": make_overlay(image, cam), "label": CLASS_NAMES[index],
                    "confidence": confidence, "scores": scores.astype(float).tolist(), "margin": margin,
                    "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                    "image_size": f"{image.width} × {image.height}", "upload_digest": upload_digest,
                }
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")
                return
    result = st.session_state.get("analysis_result")
    if result is not None and result.get("upload_digest") == upload_digest:
        render_analysis(result)
    elif result is not None:
        st.info("The uploaded image changed. Select Analyze MRI to create a new result and PDF.")
    medical_notice()


def page_about():
    hero("Project background", "About this project", "A reproducible college demonstration of transfer learning and explainable image classification.")
    st.markdown("### Objectives")
    st.markdown("- Build a modular Streamlit interface for MRI image classification.\n- Apply an EfficientNetB0 transfer-learning workflow to four dataset labels.\n- Use Grad-CAM to show coarse image regions influencing a class score.\n- Present measured evaluation results without making clinical claims.")
    st.markdown("### Working methodology")
    st.markdown("Images are checked for supported format and dimensions, resized to the model input, passed through the trained classifier, and explained with Grad-CAM. The training pipeline used a stratified training/validation split, removed exact duplicate copies within each official split, and evaluated against the separate Testing folders.")
    st.markdown("### Categories in the dataset")
    for name in CLASS_NAMES:
        st.markdown(f"**{name}.** {INFORMATION[name]}")
    st.markdown("### Responsible use")
    st.write("This interface is for education and demonstration. It is not validated for clinical use, does not establish a diagnosis, and does not prescribe medication or dosage. External validation and specialist review are required before any clinical use could be considered.")
    medical_notice()


def page_model_information():
    hero("Architecture and artifacts", "Model Information", "Details about the checkpoint currently used by this dashboard.")
    status = "Available" if MODEL_PATH.is_file() else "Not available"
    size = f"{MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB" if MODEL_PATH.is_file() else "—"
    a, b, c = st.columns(3)
    a.metric("Checkpoint status", status)
    b.metric("Checkpoint size", size)
    c.metric("Input size", "224 × 224 RGB")
    st.markdown("### Model architecture")
    st.write("EfficientNetB0 feature extractor with ImageNet initialization, global average pooling, dropout, and a four-class softmax classification head. The training process first froze the backbone, then fine-tuned its final layers.")
    st.markdown("### Output labels")
    st.dataframe({"Index": list(range(4)), "Model output": CLASS_NAMES}, hide_index=True, width="stretch")
    st.markdown("### Preprocessing and explanation")
    st.write("Uploaded images are converted to RGB and resized to 224 × 224 pixels. Grad-CAM is generated for the predicted class from the EfficientNetB0 feature map. Its overlay shows coarse model influence; it is not segmentation, a lesion mask, or a radiologist's interpretation.")
    st.markdown(f"**Checkpoint path:** `{MODEL_PATH}`")
    st.markdown("### Limitations")
    st.markdown("- The model has no validated out-of-distribution detector.\n- Softmax scores are not calibrated clinical probabilities.\n- Image quality checks cannot verify that a file is an MRI.\n- Performance depends on dataset and acquisition characteristics.\n- The model must not be used to guide care, medication, or dosage.")
    medical_notice()


def page_performance():
    hero("Measured results", "Model Performance", "Metrics computed on the deduplicated official Testing set; this page reads saved evaluation artifacts.")
    if not METRICS_PATH.is_file() or not CONFUSION_PATH.is_file():
        st.warning("Evaluation artifacts are missing. Run the training evaluation step to create the classification report and confusion matrix.")
        return
    report = json.loads(METRICS_PATH.read_text())
    accuracy = float(report["accuracy"])
    macro = report["macro avg"]
    weighted = report["weighted avg"]
    support = int(sum(report[name]["support"] for name in CLASS_NAMES))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Testing accuracy", f"{accuracy:.1%}")
    c2.metric("Macro precision", f"{macro['precision']:.1%}")
    c3.metric("Macro recall", f"{macro['recall']:.1%}")
    c4.metric("Unique test images", f"{support:,}")
    st.markdown("### Per-class metrics")
    st.dataframe([{"Category": name, "Precision": report[name]["precision"], "Recall": report[name]["recall"],
                   "F1 score": report[name]["f1-score"], "Support": int(report[name]["support"])} for name in CLASS_NAMES],
                 hide_index=True, width="stretch", column_config={
                     "Precision": st.column_config.NumberColumn(format="%.1%%"),
                     "Recall": st.column_config.NumberColumn(format="%.1%%"),
                     "F1 score": st.column_config.NumberColumn(format="%.1%%"),
                 })
    st.markdown("### Confusion matrix")
    st.image(str(CONFUSION_PATH), caption="Held-out Testing set · rows are actual labels and columns are predicted labels", width="stretch")
    st.caption(f"Weighted precision {weighted['precision']:.1%} · weighted recall {weighted['recall']:.1%} · weighted F1 {weighted['f1-score']:.1%}")
    st.warning("These dataset results are not clinical validation. Class performance is uneven; in particular, Glioma recall is lower. Model scores cannot rule in or rule out disease.")
    medical_notice()


PAGES = {
    "Home": page_home,
    "MRI Analysis": page_analysis,
    "About": page_about,
    "Model Information": page_model_information,
    "Model Performance": page_performance,
}
st.sidebar.markdown("### 🧠 NeuroVista")
st.sidebar.caption("Brain MRI Analysis · College project")
st.sidebar.markdown("---")
selected = st.sidebar.radio("Dashboard", list(PAGES), label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Local checkpoint**  \n{'Ready' if MODEL_PATH.is_file() else 'Not found'}")
st.sidebar.caption("Educational use only · Not for diagnosis")
PAGES[selected]()
