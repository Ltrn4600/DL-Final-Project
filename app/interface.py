
import sys
from pathlib import Path
from io import BytesIO

import streamlit as st
import numpy as np
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = PROJECT_ROOT / "src"
DATA_PATH = PROJECT_ROOT / "uci_har_loaded_data.npz"

# Allow Python to import predict.py from src/
sys.path.insert(0, str(SRC_DIR))

from predict import (
    load_trained_model,
    load_preprocessing_parameters,
    predict
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

ACTIVITY_CLASSES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

CHANNEL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z"
]


# ============================================================
# 3. LOAD MODEL AND PREPROCESSING PARAMETERS
# ============================================================

@st.cache_resource
def load_resources():

    model = load_trained_model()

    channel_mean, channel_std = load_preprocessing_parameters()

    return model, channel_mean, channel_std


# ============================================================
# 4. READ SENSOR CSV
# ============================================================

def read_sensor_csv(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    # Try CSV with column headers first
    df = pd.read_csv(BytesIO(file_bytes))

    # If the file has no header, read it again
    if df.shape != (128, 9):
        df = pd.read_csv(
            BytesIO(file_bytes),
            header=None
        )

    if df.shape != (128, 9):
        raise ValueError(
            "Invalid CSV shape. Expected 128 rows and 9 columns, "
            f"but received {df.shape[0]} rows and {df.shape[1]} columns."
        )

    # Check whether the uploaded columns have known names.
    # If they do, arrange them in the model's expected order.
    if all(name in df.columns for name in CHANNEL_NAMES):
        df = df[CHANNEL_NAMES]

    # Convert all values to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    if df.isnull().values.any():
        raise ValueError(
            "CSV contains missing or non-numeric values."
        )

    sensor_data = df.to_numpy(dtype=np.float32)

    if not np.isfinite(sensor_data).all():
        raise ValueError(
            "CSV contains infinite values."
        )

    return sensor_data, df


# ============================================================
# 5. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)


# ============================================================
# 6. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #172554;
    margin-bottom: 0.2rem;
}

.subtitle {
    color: #64748b;
    font-size: 1rem;
    margin-bottom: 2rem;
}

.result-card {
    background-color: #eff6ff;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #bfdbfe;
    text-align: center;
}

.result-label {
    color: #64748b;
    font-size: 0.9rem;
}

.result-value {
    color: #1d4ed8;
    font-size: 2rem;
    font-weight: 800;
}

.section-title {
    color: #172554;
    font-size: 1.35rem;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 7. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">Human Activity Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sensor-based activity classification using a trained 1D CNN model'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 8. SIDEBAR
# ============================================================

st.sidebar.title("🏃 HAR System")

st.sidebar.markdown("""
### About This Project

This system uses a trained 1D CNN model
to recognize six types of human activities
from smartphone sensor signals.

### Activities

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying
""")

st.sidebar.divider()

st.sidebar.markdown("""
### Model Information

**Model:** 1D CNN

**Input Shape:** 128 × 9

**Output Classes:** 6

**Dataset:** UCI HAR
""")


# ============================================================
# 9. LOAD MODEL
# ============================================================

try:

    model, channel_mean, channel_std = load_resources()

    st.sidebar.success("Model loaded successfully")

except Exception as e:

    st.error(f"Unable to load model or preprocessing data: {e}")

    st.stop()


# ============================================================
# 10. INPUT SECTION
# ============================================================

st.markdown(
    '<div class="section-title">📥 Sensor Data Input</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload one UCI HAR-compatible sensor CSV file to predict the human activity."
)

sensor_data = None
dataframe = None

uploaded_file = st.file_uploader(
    "Upload Sensor Data (.csv)",
    type=["csv"],
    help="CSV must contain exactly 128 rows and 9 sensor channels."
)

st.caption(
    "Required shape: 128 time steps × 9 sensor channels. "
    "Use UCI HAR-compatible values, not Sensor Logger or MotionSense CSV files directly."
)

template_df = pd.DataFrame(columns=CHANNEL_NAMES)

st.download_button(
    "Download CSV Template",
    data=template_df.to_csv(index=False),
    file_name="sensor_data_template.csv",
    mime="text/csv"
)

if uploaded_file is not None:
    try:
        sensor_data, dataframe = read_sensor_csv(uploaded_file)

        st.success("Sensor CSV uploaded successfully!")

        st.write("Sensor Data Preview")

        preview_df = pd.DataFrame(
            sensor_data,
            columns=CHANNEL_NAMES
        )

        st.dataframe(
            preview_df.head(10),
            use_container_width=True
        )

        st.caption(
            f"Data shape: {sensor_data.shape[0]} rows × "
            f"{sensor_data.shape[1]} columns"
        )

    except Exception as e:
        sensor_data = None
        st.error(str(e))


# ============================================================
# 11. SENSOR SIGNAL VISUALIZATION
# ============================================================

if sensor_data is not None:

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Sensor Signal Visualization</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The following graphs show the nine sensor channels across 128 time steps."
    )

    signal_df = pd.DataFrame(
        sensor_data,
        columns=CHANNEL_NAMES
    )

    signal_df.index.name = "Time Step"

    st.line_chart(
        signal_df,
        height=350
    )


# ============================================================
# 12. PREDICTION
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">🤖 Activity Prediction</div>',
    unsafe_allow_html=True
)

if sensor_data is None:

    st.info(
        "Please upload a valid CSV file first."
    )

else:

    if st.button(
        "🚀 Predict Human Activity",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing sensor data..."):

                result = predict(
                    model=model,
                    samples=sensor_data,
                    channel_mean=channel_mean,
                    channel_std=channel_std
                )

            predicted_class = result["predicted_class"]

            confidence = result["confidence"]

            probabilities = result["probabilities"]

            st.success("Prediction completed successfully!")

            # ------------------------------------------------
            # RESULT CARDS
            # ------------------------------------------------

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Predicted Activity
                        </div>
                        <div class="result-value">
                            {predicted_class.replace("_", " ")}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Prediction Confidence
                        </div>
                        <div class="result-value">
                            {confidence:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # ------------------------------------------------
            # PROBABILITY CHART
            # ------------------------------------------------

            st.divider()

            st.subheader("Activity Probability Distribution")

            probability_df = pd.DataFrame({
                "Activity": list(probabilities.keys()),
                "Probability (%)": list(probabilities.values())
            })

            probability_df = probability_df.sort_values(
                "Probability (%)",
                ascending=False
            )

            st.bar_chart(
                probability_df.set_index("Activity"),
                horizontal=True
            )

            st.dataframe(
                probability_df.reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Human Activity Recognition System | "
    "UCI HAR Dataset | 1D CNN Deep Learning Model"
)
