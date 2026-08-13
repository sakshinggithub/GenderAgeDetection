from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import json
from typing import Any, Optional, Tuple
import importlib
import io
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    tf = importlib.import_module("tensorflow")
except ModuleNotFoundError:
    tf = None


# ----------------------------
# App Constants and Data Types
# ----------------------------
MODEL_PATH = "gender_age_model.h5"
THRESHOLD_PATH = "gender_threshold.json"
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
INPUT_SIZE = (128, 128)


@dataclass
class PredictionResult:
    """Holds model output for a single face."""

    age: float
    gender_label: str
    gender_prob: float
    confidence: float
    age_group: str


# ----------------------------
# Utility / Core ML Functions
# ----------------------------
@st.cache_resource(show_spinner=False)
def load_gender_age_model(model_path: str = MODEL_PATH) -> Any:
    """Load and cache the trained TensorFlow/Keras model."""
    if tf is None:
        raise ModuleNotFoundError(
            "TensorFlow is not installed in the current Python environment."
        )
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train the model first to create it."
        )
    # compile=False avoids legacy optimizer/loss deserialization issues from saved H5 files.
    return tf.keras.models.load_model(model_path, compile=False)


@st.cache_resource(show_spinner=False)
def load_gender_threshold(threshold_path: str = THRESHOLD_PATH) -> float:
    """Load calibrated gender threshold if it exists, otherwise default to 0.5."""
    path = Path(threshold_path)
    if not path.exists():
        return 0.5

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        threshold = float(data.get("gender_threshold", 0.5))
        return float(np.clip(threshold, 0.05, 0.95))
    except Exception:
        return 0.5


@st.cache_resource(show_spinner=False)
def load_face_detector(cascade_path: str = FACE_CASCADE_PATH) -> cv2.CascadeClassifier:
    """Load and cache Haar Cascade face detector."""
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise ValueError("Failed to load Haar Cascade classifier.")
    return detector


def preprocess_face(face_bgr: np.ndarray) -> np.ndarray:
    """Resize face to 128x128 and return float32 RGB tensor."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(face_rgb, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def get_model_preprocess_fn(model: Any):
    """Infer preprocessing function from model backbone to match training pipeline."""
    if tf is None:
        return None

    names = [layer.name.lower() for layer in model.layers]
    joined = " ".join(names)

    if "mobilenetv2" in joined:
        return tf.keras.applications.mobilenet_v2.preprocess_input
    if "vgg16" in joined:
        return tf.keras.applications.vgg16.preprocess_input
    return None


def get_age_group(age: float) -> str:
    """Map predicted age to an age-group label."""
    if age < 13:
        return "Child"
    if age < 25:
        return "Young"
    if age < 55:
        return "Adult"
    return "Senior"


def parse_model_output(prediction: np.ndarray) -> Tuple[float, float]:
    """
    Parse model output into (age, gender_probability).

    Supports common output layouts:
    1) [age, gender_prob]
    2) [gender_prob, age]
    3) Multi-head list/tuple outputs: [age_output, gender_output] or [gender_output, age_output]
    """
    # Multi-head model output
    if isinstance(prediction, (list, tuple)) and len(prediction) == 2:
        first = np.array(prediction[0]).reshape(-1)
        second = np.array(prediction[1]).reshape(-1)

        # Heuristic: gender probability usually in [0, 1].
        if 0.0 <= float(first[0]) <= 1.0 and float(second[0]) > 1.0:
            gender_prob = float(first[0])
            age = float(second[0])
        elif 0.0 <= float(second[0]) <= 1.0 and float(first[0]) > 1.0:
            age = float(first[0])
            gender_prob = float(second[0])
        else:
            # Default assumption: [age, gender]
            age = float(first[0])
            gender_prob = float(second[0])

        return age, float(np.clip(gender_prob, 0.0, 1.0))

    # Single-output vector
    pred = np.array(prediction).reshape(-1)
    if pred.size < 2:
        raise ValueError("Model output shape not supported for age + gender prediction.")

    a, b = float(pred[0]), float(pred[1])

    # Heuristic for [age, gender] vs [gender, age]
    if 0.0 <= a <= 1.0 and b > 1.0:
        gender_prob, age = a, b
    elif 0.0 <= b <= 1.0 and a > 1.0:
        age, gender_prob = a, b
    else:
        age, gender_prob = a, b

    return age, float(np.clip(gender_prob, 0.0, 1.0))


def predict_face(model: Any, face_bgr: np.ndarray, gender_threshold: float = 0.5) -> PredictionResult:
    """Run prediction for one detected face and return structured output."""
    input_tensor = preprocess_face(face_bgr)
    preprocess_fn = get_model_preprocess_fn(model)
    if preprocess_fn is not None:
        input_tensor = preprocess_fn(input_tensor)
    else:
        # Fallback for unknown backbones.
        input_tensor = input_tensor / 255.0

    raw_pred = model.predict(input_tensor, verbose=0)
    age, gender_prob = parse_model_output(raw_pred)

    # UTKFace gender encoding: 0=Male, 1=Female.
    gender_label = "Female" if gender_prob >= gender_threshold else "Male"
    confidence = gender_prob if gender_label == "Female" else (1.0 - gender_prob)

    # Keep age realistic.
    age = float(np.clip(age, 0, 100))

    return PredictionResult(
        age=age,
        gender_label=gender_label,
        gender_prob=gender_prob,
        confidence=confidence,
        age_group=get_age_group(age),
    )


def detect_faces(detector: cv2.CascadeClassifier, frame_bgr: np.ndarray) -> np.ndarray:
    """Detect faces in frame and return bounding boxes."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    min_face = max(24, min(h, w) // 8)

    # Multi-pass detection improves results for tightly cropped or low-contrast faces.
    passes = [
        (gray, 1.15, 4, (min_face, min_face)),
        (gray, 1.08, 3, (20, 20)),
        (cv2.equalizeHist(gray), 1.08, 3, (20, 20)),
    ]

    for image_src, scale, neighbors, min_size in passes:
        faces = detector.detectMultiScale(
            image_src,
            scaleFactor=scale,
            minNeighbors=neighbors,
            minSize=min_size,
        )
        if len(faces) > 0:
            return faces

    return np.array([])


def draw_prediction_box(
    frame_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    result: PredictionResult,
) -> np.ndarray:
    """Draw bounding box and prediction text on frame."""
    x, y, w, h = box
    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 180), 2)

    label = (
        f"{result.gender_label} ({result.confidence * 100:.1f}%) | "
        f"Age: {result.age:.1f} ({result.age_group})"
    )

    y_text = y - 10 if y - 10 > 15 else y + 18
    cv2.rectangle(
        frame_bgr,
        (x, y_text - 18),
        (x + max(240, 8 * len(label) // 2), y_text + 6),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame_bgr,
        label,
        (x + 4, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 220),
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


def expand_face_box(
    box: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int, int],
    margin_ratio: float = 0.2,
) -> Tuple[int, int, int, int]:
    """Expand a face box to include more context for age estimation."""
    x, y, w, h = box
    height, width = frame_shape[:2]

    pad_w = int(w * margin_ratio)
    pad_h = int(h * margin_ratio)

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(width, x + w + pad_w)
    y2 = min(height, y + h + pad_h)

    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def run_inference_on_image(
    model: Any,
    detector: cv2.CascadeClassifier,
    image_bgr: np.ndarray,
    gender_threshold: float = 0.5,
) -> Tuple[np.ndarray, list]:
    """Detect faces and annotate predictions on a BGR image."""
    output = image_bgr.copy()
    faces = detect_faces(detector, output)
    results = []

    # If no face is detected, return no prediction instead of guessing from whole image.
    if len(faces) == 0:
        return output, results

    for (x, y, w, h) in faces:
        ex, ey, ew, eh = expand_face_box((x, y, w, h), output.shape, margin_ratio=0.2)
        face_crop = output[ey : ey + eh, ex : ex + ew]
        if face_crop.size == 0:
            continue

        pred = predict_face(model, face_crop, gender_threshold=gender_threshold)
        results.append(pred)
        output = draw_prediction_box(output, (x, y, w, h), pred)

    return output, results


# ----------------------------
# Streamlit UI Helpers
# ----------------------------
def inject_dark_theme() -> None:
    """Inject custom CSS for a modern dark-themed interface."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --bg-main: #070a12;
            --bg-layer: #0f1420;
            --bg-card: #121a2a;
            --text-primary: #e8f0ff;
            --text-muted: #9db1cc;
            --accent: #3dd9ff;
            --accent-2: #43f0c2;
            --accent-warm: #ffd166;
            --border: #263247;
        }

        .stApp {
            font-family: 'Space Grotesk', sans-serif;
            background:
                radial-gradient(circle at 12% 18%, rgba(61, 217, 255, 0.18) 0%, transparent 30%),
                radial-gradient(circle at 85% 2%, rgba(67, 240, 194, 0.16) 0%, transparent 34%),
                radial-gradient(circle at 50% 85%, rgba(255, 209, 102, 0.08) 0%, transparent 28%),
                var(--bg-main);
            color: var(--text-primary);
        }

        .main .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 2.3rem;
        }

        .title-wrap {
            padding: 1.6rem 1.8rem;
            border: 1px solid var(--border);
            background:
                linear-gradient(125deg, rgba(61, 217, 255, 0.12), rgba(67, 240, 194, 0.05)),
                var(--bg-layer);
            border-radius: 22px;
            margin-bottom: 1.1rem;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
        }

        .hero-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 0.9rem;
        }

        .hero-chip {
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            border: 1px solid var(--border);
            color: var(--text-muted);
            font-size: 0.82rem;
            background: rgba(255, 255, 255, 0.02);
        }

        .section-title {
            letter-spacing: 0.3px;
            margin-top: 0.2rem;
            margin-bottom: 0.7rem;
            color: var(--text-primary);
        }

        .panel {
            border: 1px solid var(--border);
            background: linear-gradient(155deg, rgba(255, 255, 255, 0.03), rgba(255, 255, 255, 0.01));
            border-radius: 16px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }

        .result-card {
            background:
                linear-gradient(160deg, rgba(61, 217, 255, 0.08), rgba(255, 255, 255, 0.00)),
                var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem 1.05rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 10px 22px rgba(0, 0, 0, 0.2);
        }

        .dashboard-card {
            background: linear-gradient(145deg, rgba(42, 109, 244, 0.22), rgba(25, 198, 210, 0.10));
            border: 1px solid rgba(122, 176, 255, 0.18);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            min-height: 110px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.18);
        }

        .dashboard-label {
            color: var(--text-muted);
            font-size: 0.85rem;
            margin-bottom: 0.25rem;
        }

        .dashboard-value {
            color: var(--text-primary);
            font-size: 1.5rem;
            font-weight: 700;
            margin: 0;
        }

        .dashboard-subtext {
            color: #c7d7ef;
            font-size: 0.9rem;
            margin-top: 0.25rem;
        }

        .metric-line {
            font-size: 1rem;
            margin: 0.15rem 0;
        }

        .small-note {
            color: var(--text-muted);
            font-size: 0.9rem;
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif;
            letter-spacing: 0.2px;
        }

        p, li, div, label {
            font-family: 'Space Grotesk', sans-serif;
        }

        code {
            font-family: 'IBM Plex Mono', monospace;
        }

        div.stButton > button {
            width: 100%;
            border-radius: 12px;
            border: 1px solid #2f4867;
            color: #eaf5ff;
            background: linear-gradient(120deg, #21344d, #1a2640);
            font-weight: 600;
            letter-spacing: 0.2px;
            transition: all 0.2s ease;
            box-shadow: 0 8px 18px rgba(0, 0, 0, 0.28);
        }

        div.stButton > button:hover {
            transform: translateY(-1px);
            border-color: #4ea0df;
            box-shadow: 0 10px 20px rgba(62, 136, 196, 0.24);
        }

        section[data-testid="stFileUploader"] {
            border: 1px dashed #3f5272;
            border-radius: 14px;
            padding: 0.5rem;
            background: rgba(255, 255, 255, 0.015);
        }

        section[data-testid="stFileUploader"] button,
        section[data-testid="stFileUploader"] button:hover,
        section[data-testid="stFileUploader"] button:focus,
        section[data-testid="stFileUploader"] button:active {
            background: linear-gradient(135deg, #2a6df4, #19c6d2) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            box-shadow: 0 10px 24px rgba(34, 130, 255, 0.28) !important;
        }

        section[data-testid="stFileUploader"] button span,
        section[data-testid="stFileUploader"] button svg {
            color: #ffffff !important;
            fill: #ffffff !important;
        }

        section[data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] {
            background: linear-gradient(135deg, #2a6df4, #19c6d2) !important;
        }

        section[data-testid="stSidebar"] {
            background:
                linear-gradient(170deg, rgba(79, 181, 255, 0.25), rgba(67, 240, 194, 0.16)),
                #15304f;
            border-right: 1px solid var(--border);
        }

        section[data-testid="stSidebar"] * {
            color: #ecf6ff !important;
        }

        section[data-testid="stSidebar"] .stRadio > label {
            font-weight: 600;
            color: #f2f8ff !important;
        }

        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 10px;
            padding: 0.4rem 0.55rem;
            margin-bottom: 0.35rem;
        }

        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
            border-color: #e1f2ff;
            background: rgba(255, 255, 255, 0.2);
        }

        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label[data-checked="true"] {
            background: rgba(31, 225, 255, 0.26);
            border-color: #c8f4ff;
        }

        .stSpinner > div {
            border-top-color: var(--accent) !important;
            border-right-color: var(--accent-2) !important;
        }

        [data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid var(--border);
        }

        hr {
            border-color: #243044;
        }

        @media (max-width: 768px) {
            .main .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1.2rem;
            }

            .title-wrap {
                padding: 1.2rem;
            }

            section[data-testid="stSidebar"] {
                min-width: 260px;
            }

            .hero-chip {
                font-size: 0.76rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render app title and subtitle."""
    st.markdown(
        """
        <div class="title-wrap">
            <h1 style="margin:0; font-size:2.05rem;">Gender and Age Detection using Deep Learning</h1>
            <p style="margin:0.45rem 0 0 0; color:#9db1cc;">
                Professional AI vision interface powered by Haar face detection and TensorFlow/Keras inference.
            </p>
            <div class="hero-chip-row">
                <span class="hero-chip">Real-time Webcam Analysis</span>
                <span class="hero-chip">128 x 128 Face Preprocessing</span>
                <span class="hero-chip">Age + Gender Multi-output Inference</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_results(results: list) -> None:
    """Display prediction results as modern cards in UI."""
    if not results:
        st.warning("No face detected. Try another image or better lighting.")
        return

    for idx, result in enumerate(results, start=1):
        st.markdown(
            f"""
            <div class="result-card">
                <h4 style="margin:0 0 0.5rem 0;">Face {idx}</h4>
                <p class="metric-line"><b>Gender:</b> {result.gender_label}</p>
                <p class="metric-line"><b>Age:</b> {result.age:.1f}</p>
                <p class="metric-line"><b>Confidence:</b> {result.confidence * 100:.2f}%</p>
                <p class="metric-line"><b>Age Group:</b> {result.age_group}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_prediction_rows(results: list, source_name: str) -> list[dict[str, Any]]:
    """Convert prediction objects into history rows."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for index, result in enumerate(results, start=1):
        rows.append(
            {
                "timestamp": timestamp,
                "source": source_name,
                "face_index": index,
                "gender": result.gender_label,
                "age": round(float(result.age), 1),
                "confidence": round(float(result.confidence) * 100, 2),
                "age_group": result.age_group,
            }
        )
    return rows


def append_prediction_history(results: list, source_name: str) -> None:
    """Store predictions in session state for history and export."""
    if not results:
        return

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    st.session_state.prediction_history.extend(build_prediction_rows(results, source_name))
    st.session_state.prediction_history = st.session_state.prediction_history[-30:]


def render_prediction_history_panel() -> None:
    """Show recent predictions with CSV export and reset options."""
    history = st.session_state.get("prediction_history", [])

    st.markdown('<h3 class="section-title">Prediction History</h3>', unsafe_allow_html=True)
    st.markdown(
        "<div class='panel'><p class='small-note' style='margin:0;'>"
        "Recent predictions are stored only in this session so you can compare results and export them."
        "</p></div>",
        unsafe_allow_html=True,
    )

    if not history:
        st.info("No history yet. Run one or more predictions to populate this panel.")
        return

    df = pd.DataFrame(history)
    latest = df.iloc[-1]

    stat_col1, stat_col2, stat_col3 = st.columns(3)
    with stat_col1:
        st.markdown(
            f"""
            <div class='result-card'>
                <h4 style='margin:0 0 0.35rem 0;'>Total Records</h4>
                <p class='metric-line'><b>{len(df)}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with stat_col2:
        st.markdown(
            f"""
            <div class='result-card'>
                <h4 style='margin:0 0 0.35rem 0;'>Latest Gender</h4>
                <p class='metric-line'><b>{latest['gender']}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with stat_col3:
        st.markdown(
            f"""
            <div class='result-card'>
                <h4 style='margin:0 0 0.35rem 0;'>Latest Age Group</h4>
                <p class='metric-line'><b>{latest['age_group']}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_data = df.to_csv(index=False).encode("utf-8")
    button_col1, button_col2 = st.columns(2)
    with button_col1:
        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with button_col2:
        if st.button("Clear History", use_container_width=True):
            st.session_state.prediction_history = []
            st.rerun()


def render_dashboard_overview() -> None:
    """Render a compact dashboard summary for the current session."""
    history = st.session_state.get("prediction_history", [])
    if history:
        df = pd.DataFrame(history)
        avg_conf = float(df["confidence"].mean())
        latest_age = float(df.iloc[-1]["age"])
        face_count = int(len(df))
        dominant_group = str(df["age_group"].mode().iloc[0]) if not df["age_group"].mode().empty else "-"
    else:
        df = pd.DataFrame(columns=["gender", "age", "confidence", "age_group"])
        avg_conf = 0.0
        latest_age = 0.0
        face_count = 0
        dominant_group = "-"

    st.markdown('<h3 class="section-title">Dashboard Overview</h3>', unsafe_allow_html=True)
    st.markdown(
        "<div class='panel'><p class='small-note' style='margin:0;'>"
        "A quick snapshot of model activity, recent outputs, and prediction quality."
        "</p></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Faces Analyzed", face_count, "Session predictions"),
        (c2, "Avg Confidence", f"{avg_conf:.1f}%", "Current session average"),
        (c3, "Latest Age", f"{latest_age:.1f}", "Most recent output"),
        (c4, "Top Age Group", dominant_group, "Most frequent group"),
    ]
    for col, title, value, subtext in cards:
        with col:
            st.markdown(
                f"""
                <div class='dashboard-card'>
                    <div class='dashboard-label'>{title}</div>
                    <p class='dashboard-value'>{value}</p>
                    <div class='dashboard-subtext'>{subtext}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if not df.empty:
        st.markdown('<h4 class="section-title">Age Group Trend</h4>', unsafe_allow_html=True)
        trend = df.groupby("age_group").size().reindex(["Child", "Young", "Adult", "Senior"]).fillna(0)
        st.bar_chart(trend)


def render_upload_page(model: Any, detector: cv2.CascadeClassifier) -> None:
    """Image upload page for face detection and prediction."""
    render_dashboard_overview()

    st.markdown('<h3 class="section-title">Upload Image</h3>', unsafe_allow_html=True)
    st.markdown(
        "<div class='panel'><p class='small-note' style='margin:0;'>"
        "Upload a face image to run instant age and gender analysis with confidence scoring."
        "</p></div>",
        unsafe_allow_html=True,
    )

    gender_threshold = load_gender_threshold()

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if not uploaded_file:
        st.info("Upload an image to get started.")
        return

    pil_img = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(pil_img)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    with st.spinner("Detecting faces and predicting age/gender..."):
        annotated_bgr, results = run_inference_on_image(model, detector, image_bgr, gender_threshold=gender_threshold)

    append_prediction_history(results, uploaded_file.name)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.image(image_rgb, caption="Original Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.image(annotated_rgb, caption="Detected Faces", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<h3 class="section-title">Predictions</h3>', unsafe_allow_html=True)
    render_prediction_results(results)
    render_prediction_history_panel()


def process_frame_realtime(
    frame_bgr: np.ndarray,
    model: Any,
    detector: cv2.CascadeClassifier,
    gender_threshold: float = 0.5,
) -> np.ndarray:
    """Process a webcam frame for real-time visualization."""
    annotated, _ = run_inference_on_image(model, detector, frame_bgr, gender_threshold=gender_threshold)
    return annotated


def stop_webcam_capture() -> None:
    """Release webcam resources safely if they are active."""
    cap = st.session_state.get("webcam_cap")
    if cap is not None:
        cap.release()
    st.session_state.webcam_cap = None
    st.session_state.webcam_active = False
    cv2.destroyAllWindows()


def render_webcam_page(model: Any, detector: cv2.CascadeClassifier) -> None:
    """Webcam page with real-time OpenCV face detection and predictions."""
    st.markdown('<h3 class="section-title">Webcam Real-time Detection</h3>', unsafe_allow_html=True)
    st.markdown(
        "<div class='panel'><p class='small-note' style='margin:0;'>"
        "Start webcam to run frame-by-frame face detection and live age-gender prediction overlays."
        "</p></div>",
        unsafe_allow_html=True,
    )

    gender_threshold = load_gender_threshold()

    if "webcam_active" not in st.session_state:
        st.session_state.webcam_active = False
    if "webcam_cap" not in st.session_state:
        st.session_state.webcam_cap = None

    col_start, col_stop = st.columns(2)
    with col_start:
        start_clicked = st.button("Start Webcam Stream", use_container_width=True)
    with col_stop:
        stop_clicked = st.button("Stop and Release Camera", use_container_width=True)

    if start_clicked and not st.session_state.webcam_active:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Unable to access webcam. Check camera permissions and availability.")
            stop_webcam_capture()
            return

        st.session_state.webcam_cap = cap
        st.session_state.webcam_active = True

    if stop_clicked:
        stop_webcam_capture()
        st.success("Webcam stopped safely.")
        return

    if not st.session_state.webcam_active:
        st.info("Click 'Start Webcam' to begin real-time face detection.")
        return

    cap = st.session_state.get("webcam_cap")
    if cap is None:
        st.session_state.webcam_active = False
        st.warning("Webcam is not initialized. Start webcam again.")
        return

    success, frame_bgr = cap.read()
    if not success:
        st.error("Failed to read frame from webcam.")
        stop_webcam_capture()
        return

    processed_bgr, results = run_inference_on_image(model, detector, frame_bgr, gender_threshold=gender_threshold)
    append_prediction_history(results, "webcam_frame")
    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.image(processed_rgb, caption="Live Webcam Feed", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if results:
        top_result = max(results, key=lambda item: item.confidence)
        st.markdown(
            (
                f"**Live Result:** {top_result.gender_label} | "
                f"Age: {top_result.age:.1f} | "
                f"Confidence: {top_result.confidence * 100:.2f}% | "
                f"Age Group: {top_result.age_group}"
            )
        )
    else:
        st.markdown("**Live Result:** No face detected")

    render_prediction_history_panel()

    # Re-render periodically for a near real-time stream while keeping UI responsive.
    time.sleep(0.03)
    st.rerun()


def render_about_page() -> None:
    """About/help section."""
    st.markdown('<h3 class="section-title">About This Project</h3>', unsafe_allow_html=True)
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown(
        """
        This Streamlit app performs:
        - Face detection using Haar Cascade (OpenCV)
        - Face preprocessing: resize to 128x128 and normalization
        - Age prediction (regression)
        - Gender prediction (binary classification)

        **Expected model file:** `gender_age_model.h5`

        For best results:
        - Use clear frontal faces
        - Ensure good lighting
        - Keep the face reasonably centered
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_model_setup_help(model_path: str = MODEL_PATH) -> None:
    """Show a friendly setup message when model file is missing."""
    st.warning(
        "Model file is missing. Train the model first, then reload the app."
    )
    st.markdown(
        f"""
        <div class='panel'>
            <p class='metric-line'><b>Expected model:</b> {model_path}</p>
            <p class='metric-line'><b>Run this command:</b></p>
            <p class='small-note' style='margin-top:0.3rem;'>
                python train_transfer_learning.py --data_dir dataset --base mobilenetv2 --initial_epochs 10 --fine_tune_epochs 8 --out {model_path}
            </p>
            <p class='metric-line' style='margin-top:0.65rem;'><b>Then run:</b></p>
            <p class='small-note' style='margin-top:0.3rem;'>
                python -m streamlit run app.py
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tensorflow_setup_help() -> None:
    """Show setup instructions when TensorFlow is missing in active environment."""
    st.error("TensorFlow is missing in the current environment.")
    st.markdown(
        """
        <div class='panel'>
            <p class='metric-line'><b>Why this happens:</b> app is running from `.venv` where TensorFlow is not installed.</p>
            <p class='metric-line'><b>Use this exact launcher:</b></p>
            <p class='small-note' style='margin-top:0.3rem;'>
                run_app.bat
            </p>
            <p class='metric-line' style='margin-top:0.65rem;'><b>Or use PowerShell:</b></p>
            <p class='small-note' style='margin-top:0.3rem;'>
                .\\run_app.ps1
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
# ----------------------------
# Main App Entrypoint
# ----------------------------
def main() -> None:
    st.set_page_config(
        page_title="Gender and Age Detection",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_dark_theme()
    render_header()

    if tf is None:
        render_tensorflow_setup_help()
        st.stop()

    st.sidebar.markdown("## Vision Console")
    st.sidebar.markdown("<p class='small-note'>Choose a workspace module</p>", unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Navigation",
        ["Upload Image", "Webcam", "About"],
        index=0,
    )

    # Load resources once and reuse.
    model: Optional[Any] = None
    detector: Optional[cv2.CascadeClassifier] = None

    try:
        with st.spinner("Loading face detector..."):
            detector = load_face_detector()
    except Exception as exc:
        st.error(f"Detector initialization error: {exc}")
        st.stop()

    try:
        with st.spinner("Loading trained model..."):
            model = load_gender_age_model()
    except Exception:
        model = None

    if model is None:
        render_model_setup_help(MODEL_PATH)
        if page == "About":
            render_about_page()
        st.stop()

    if page == "Upload Image":
        render_upload_page(model, detector)
    elif page == "Webcam":
        render_webcam_page(model, detector)
    else:
        render_about_page()


if __name__ == "__main__":
    main()
