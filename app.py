
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import json
import plotly.express as px

from PIL import Image
from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "agrovision_cnn.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = REPORT_DIR / "inspection_history.csv"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. PROFESSIONAL CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F5F7F1;
}

[data-testid="stSidebar"] {
    background-color: #173D2A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #173D2A;
    margin-bottom: 0px;
}

.subtitle {
    color: #6B7C70;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    border: 1px solid #E5EBE2;
    border-radius: 15px;
    padding: 22px;
    min-height: 125px;
}

.metric-label {
    color: #718075;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #173D2A;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #173D2A;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E5EBE2;
}

div.stButton > button {
    background-color: #246B45;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover {
    background-color: #174D30;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


@st.cache_data
def load_class_names():

    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            f"Class names not found: {CLASS_PATH}"
        )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)

    return names


# ==========================================
# 5. LOAD APPLICATION DATA
# ==========================================

try:
    model = load_model()
    class_names = load_class_names()

    MODEL_READY = True
    MODEL_ERROR = None

except Exception as error:

    MODEL_READY = False
    MODEL_ERROR = str(error)


# ==========================================
# 6. INSPECTION HISTORY
# ==========================================

def load_history():

    if HISTORY_FILE.exists():

        try:
            return pd.read_csv(HISTORY_FILE)

        except Exception:
            return pd.DataFrame()

    return pd.DataFrame(
        columns=[
            "Date",
            "Image",
            "Predicted Disease",
            "Confidence (%)",
            "Affected Area (%)",
            "Severity"
        ]
    )


def save_inspection(record):

    history = load_history()

    new_record = pd.DataFrame([record])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(HISTORY_FILE, index=False)


# ==========================================
# 7. IMAGE PREDICTION
# ==========================================

def predict_disease(image):

    resized_image = image.resize((224, 224))

    image_array = np.array(resized_image).astype("float32")

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    return predicted_class, confidence, predictions


# ==========================================
# 8. DISEASE SEVERITY ESTIMATION
# ==========================================

def analyze_severity(image):

    image_array = np.array(image.convert("RGB"))

    hsv = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2HSV
    )

    # Approximate plant/leaf pixels
    leaf_mask = cv2.inRange(
        hsv,
        np.array([5, 35, 25]),
        np.array([100, 255, 255])
    )

    # Suspected yellow/brown regions
    affected_mask = cv2.inRange(
        hsv,
        np.array([5, 40, 30]),
        np.array([40, 255, 255])
    )

    kernel = np.ones((5, 5), np.uint8)

    leaf_mask = cv2.morphologyEx(
        leaf_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    affected_mask = cv2.bitwise_and(
        affected_mask,
        leaf_mask
    )

    leaf_pixels = np.count_nonzero(leaf_mask)

    affected_pixels = np.count_nonzero(affected_mask)

    if leaf_pixels == 0:
        severity = 0.0
    else:
        severity = (
            affected_pixels / leaf_pixels
        ) * 100

    # Limit percentage
    severity = min(severity, 100.0)

    # Highlight suspected regions
    highlighted = image_array.copy()

    highlighted[affected_mask > 0] = (
        255, 40, 40
    )

    return severity, highlighted, affected_mask


def get_severity_label(value):

    if value < 10:
        return "Low"

    elif value < 30:
        return "Moderate"

    else:
        return "High"


# ==========================================
# 9. TREATMENT RECOMMENDATIONS
# ==========================================

def get_recommendations(disease):

    disease_lower = disease.lower()

    if "healthy" in disease_lower:

        return (
            "No disease detected in the predicted class. "
            "Continue regular crop monitoring.",
            "Maintain balanced irrigation, nutrition and "
            "regular field inspections."
        )

    elif "early_blight" in disease_lower:

        return (
            "Remove affected leaves and seek local advice "
            "about an approved disease-control treatment.",
            "Avoid overhead watering and maintain proper "
            "plant spacing."
        )

    elif "late_blight" in disease_lower:

        return (
            "Remove infected plant material and consult "
            "an agricultural specialist promptly.",
            "Monitor crops regularly and avoid prolonged "
            "leaf wetness."
        )

    elif "bacterial" in disease_lower:

        return (
            "Remove severely infected plant material. "
            "Consult an agricultural expert for diagnosis.",
            "Use disease-free seeds and sanitize gardening tools."
        )

    elif "powdery_mildew" in disease_lower:

        return (
            "Remove heavily affected leaves and seek "
            "advice on locally approved treatments.",
            "Improve air circulation and avoid excessive "
            "humidity."
        )

    elif "rust" in disease_lower:

        return (
            "Remove heavily infected leaves where practical "
            "and consult a crop specialist.",
            "Monitor nearby plants and maintain good field hygiene."
        )

    elif "mosaic" in disease_lower or "virus" in disease_lower:

        return (
            "Isolate severely affected plants and consult "
            "an agricultural specialist.",
            "Monitor insect vectors and use healthy planting material."
        )

    elif "scab" in disease_lower:

        return (
            "Remove affected plant debris and seek "
            "local disease-management advice.",
            "Maintain orchard hygiene and monitor new growth."
        )

    else:

        return (
            "Confirm the diagnosis with an agricultural "
            "expert before selecting a treatment.",
            "Maintain crop hygiene, proper spacing and "
            "regular monitoring."
        )


# ==========================================
# 10. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    """
    <h1 style='font-size:27px; color:white;'>
    🌿 AgroVision AI
    </h1>
    <p style='color:#C5D9CA;'>
    Smart Crop Health Intelligence
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Inspect Leaf",
        "Inspection History"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **AI SYSTEM STATUS**
    """
)

if MODEL_READY:

    st.sidebar.success("CNN Model Loaded")

    st.sidebar.caption(
        f"{len(class_names)} disease classes available"
    )

else:

    st.sidebar.error("Model Not Available")

    st.sidebar.caption(MODEL_ERROR)


st.sidebar.markdown(
    """
    <br>
    <p style='color:#C5D9CA; font-size:12px;'>
    AgroVision AI | Crop Intelligence Platform
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 11. DASHBOARD HOME
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Crop Health Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor crop conditions and analyze disease inspections.</div>',
        unsafe_allow_html=True
    )

    history = load_history()

    total = len(history)

    if total > 0:

        avg_confidence = history["Confidence (%)"].mean()

        avg_severity = history["Affected Area (%)"].mean()

        diseased = (
            ~history["Predicted Disease"]
            .astype(str)
            .str.contains("healthy", case=False)
        ).sum()

    else:

        avg_confidence = 0
        avg_severity = 0
        diseased = 0

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (col1, "Total Inspections", total),
        (col2, "Disease Predictions", diseased),
        (col3, "Average Confidence", f"{avg_confidence:.1f}%"),
        (col4, "Average Affected Area", f"{avg_severity:.1f}%")
    ]

    for column, label, value in metrics:

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Welcome to AgroVision AI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a crop leaf image to identify possible diseases, "
        "estimate affected areas and receive general prevention guidance."
    )

    if not MODEL_READY:

        st.error(
            "The trained model could not be loaded. "
            "Check your models folder."
        )

    else:

        st.success(
            f"AI model ready — {len(class_names)} classes supported."
        )

    if total > 0:

        st.markdown(
            '<div class="section-title">Recent Inspections</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            history.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 12. LEAF INSPECTION PAGE
# ==========================================

elif page == "Inspect Leaf":

    st.markdown(
        '<div class="main-title">Leaf Disease Inspection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a clear leaf image for AI analysis.</div>',
        unsafe_allow_html=True
    )

    if not MODEL_READY:

        st.error(
            f"Model loading failed: {MODEL_ERROR}"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload Crop Leaf Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### Image Information")

                st.write("Image size:", image.size)

                st.write("Image format:", uploaded_file.type)

                st.write("Image mode:", image.mode)

            st.divider()

            if st.button(
                "Analyze Crop Image",
                use_container_width=True
            ):

                with st.spinner("Analyzing crop image..."):

                    disease, confidence, probabilities = predict_disease(
                        image
                    )

                    severity, highlighted, mask = analyze_severity(
                        image
                    )

                    severity_label = get_severity_label(severity)

                    treatment, prevention = get_recommendations(
                        disease
                    )

                st.session_state["inspection_result"] = {
                    "disease": disease,
                    "confidence": confidence,
                    "severity": severity,
                    "severity_label": severity_label,
                    "highlighted": highlighted,
                    "treatment": treatment,
                    "prevention": prevention
                }

                # Save inspection
                record = {
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Image": uploaded_file.name,
                    "Predicted Disease": disease,
                    "Confidence (%)": round(confidence, 2),
                    "Affected Area (%)": round(severity, 2),
                    "Severity": severity_label
                }

                save_inspection(record)

                st.session_state["last_saved"] = (
                    uploaded_file.name
                )

            # Display results
            if "inspection_result" in st.session_state:

                result = st.session_state["inspection_result"]

                st.divider()

                st.markdown("## AI Analysis Results")

                result1, result2, result3 = st.columns(3)

                with result1:

                    st.metric(
                        "Predicted Class",
                        result["disease"].replace("___", " - ")
                    )

                with result2:

                    st.metric(
                        "Prediction Confidence",
                        f'{result["confidence"]:.2f}%'
                    )

                with result3:

                    st.metric(
                        "Estimated Affected Area",
                        f'{result["severity"]:.2f}%'
                    )

                st.info(
                    f'Severity Level: {result["severity_label"]}'
                )

                st.progress(
                    min(
                        max(
                            int(result["confidence"]),
                            0
                        ),
                        100
                    )
                )

                st.markdown("### Affected Region Visualization")

                st.image(
                    result["highlighted"],
                    caption="Red regions indicate suspected yellow/brown areas.",
                    use_container_width=True
                )

                st.markdown("### Treatment Recommendations")

                st.success(result["treatment"])

                st.markdown("### Prevention Guidelines")

                st.info(result["prevention"])

                st.warning(
                    "AI predictions and color-based severity estimates "
                    "are not confirmed agricultural diagnoses. "
                    "Consult an agricultural expert before treatment."
                )


# ==========================================
# 13. INSPECTION HISTORY PAGE
# ==========================================

elif page == "Inspection History":

    st.markdown(
        '<div class="main-title">Inspection History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Review previously analyzed crop images.</div>',
        unsafe_allow_html=True
    )

    history = load_history()

    if history.empty:

        st.info(
            "No inspection records available. "
            "Analyze a leaf image to create your first record."
        )

    else:

        st.markdown("### Inspection Records")

        st.dataframe(
            history.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("### Disease Frequency")

        disease_counts = (
            history["Predicted Disease"]
            .value_counts()
            .reset_index()
        )

        disease_counts.columns = [
            "Disease",
            "Inspections"
        ]

        fig = px.bar(
            disease_counts,
            x="Disease",
            y="Inspections",
            color="Inspections",
            title="Disease Inspection Frequency",
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_tickangle=-40,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Affected Area Distribution")

        fig2 = px.histogram(
            history,
            x="Affected Area (%)",
            nbins=10,
            title="Severity Distribution",
            template="plotly_white"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # CSV download
        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Inspection History CSV",
            data=csv,
            file_name="AgroVision_Inspection_History.csv",
            mime="text/csv"
        )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()
st.markdown(
    """
    <div style='text-align:center; color:#718075; font-size:12px;'>
        AgroVision AI | Smart Crop Health & Disease Intelligence System
        <br>
        AI-assisted crop analysis for agricultural monitoring
    </div>
    """,
    unsafe_allow_html=True
)
