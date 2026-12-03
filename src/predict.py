"""Inference utilities for trained HAR models.

TODO: implement checkpoint loading and input preprocessing consistently with
the training pipeline.
"""

from pathlib import Path
import numpy as np
import tensorflow as tf


# =========================================================
# 1. CONFIGURATION
# =========================================================

ACTIVITY_CLASSES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

NUM_CLASSES = len(ACTIVITY_CLASSES)
INPUT_SHAPE = (128, 9)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =========================================================
# 2. FIND MODEL AND PREPROCESSING FILE
# =========================================================

def find_model_path():
    """
    Search for best_model.keras in common project locations.
    """

    candidates = [
        PROJECT_ROOT / "models" / "best_model.keras",
        PROJECT_ROOT / "best_model.keras",
        PROJECT_ROOT / "model_outputs" / "best_model.keras",
        PROJECT_ROOT / "models" / "best_har_cnn.keras",
        PROJECT_ROOT / "model_outputs" / "best_har_cnn.keras",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Trained model not found.\n"
        "Please place best_model.keras in the models folder "
        "or update the model path."
    )


def find_preprocessing_data():
    """
    Find the processed dataset containing channel_mean
    and channel_std.
    """

    candidates = [
        PROJECT_ROOT / "uci_har_processed_data.npz",
        PROJECT_ROOT / "data" / "uci_har_processed_data.npz",
        PROJECT_ROOT / "dataset" / "uci_har_processed_data.npz",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "uci_har_processed_data.npz not found.\n"
        "The prediction pipeline requires channel_mean "
        "and channel_std from the training preprocessing."
    )


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

def load_trained_model(checkpoint_path=None):
    """
    Load the trained Keras model.

    Parameters
    ----------
    checkpoint_path : str or Path, optional
        Custom model path.

    Returns
    -------
    model : tensorflow.keras.Model
        Loaded trained model.
    """

    if checkpoint_path is None:
        checkpoint_path = find_model_path()

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {checkpoint_path}"
        )

    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    print(f"Model loaded successfully: {checkpoint_path}")

    return model


# =========================================================
# 4. LOAD STANDARDIZATION PARAMETERS
# =========================================================

def load_preprocessing_parameters(data_path=None):
    """
    Load channel_mean and channel_std saved during training
    preprocessing.

    These parameters must be the same parameters used
    during model training.
    """

    if data_path is None:
        data_path = find_preprocessing_data()

    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Preprocessing data not found: {data_path}"
        )

    data = np.load(data_path)

    if "channel_mean" not in data:
        raise KeyError(
            "channel_mean is missing from the processed dataset."
        )

    if "channel_std" not in data:
        raise KeyError(
            "channel_std is missing from the processed dataset."
        )

    channel_mean = data["channel_mean"].astype(np.float32)
    channel_std = data["channel_std"].astype(np.float32)

    if channel_mean.shape != (9,):
        raise ValueError(
            f"Unexpected channel_mean shape: {channel_mean.shape}"
        )

    if channel_std.shape != (9,):
        raise ValueError(
            f"Unexpected channel_std shape: {channel_std.shape}"
        )

    # Prevent division by zero
    channel_std[channel_std == 0] = 1.0

    return channel_mean, channel_std


# =========================================================
# 5. PREPROCESS SENSOR INPUT
# =========================================================

def preprocess_sensor_data(
    samples,
    channel_mean,
    channel_std
):
    """
    Convert sensor input into the model's expected format.

    Expected input:
        (128, 9)      -> one sample
        (N, 128, 9)    -> multiple samples

    Returns:
        Standardized sensor data with shape (N, 128, 9)
    """

    samples = np.asarray(samples, dtype=np.float32)

    # Convert a single sample into batch format
    if samples.shape == INPUT_SHAPE:
        samples = np.expand_dims(samples, axis=0)

    if samples.ndim != 3:
        raise ValueError(
            "Input must have shape (128, 9) or (N, 128, 9). "
            f"Received: {samples.shape}"
        )

    if samples.shape[1:] != INPUT_SHAPE:
        raise ValueError(
            "Incorrect sensor input shape. "
            f"Expected (N, 128, 9), received {samples.shape}"
        )

    if not np.isfinite(samples).all():
        raise ValueError(
            "Sensor data contains NaN or infinite values."
        )

    # Standardize using training parameters
    samples = (
        samples - channel_mean.reshape(1, 1, 9)
    ) / channel_std.reshape(1, 1, 9)

    return samples.astype(np.float32)


# =========================================================
# 6. PREDICTION
# =========================================================

def predict(
    model,
    samples,
    channel_mean=None,
    channel_std=None,
    preprocessing_data_path=None
):
    """
    Predict human activities from sensor data.

    Parameters
    ----------
    model :
        Loaded Keras model.

    samples :
        Sensor data with shape (128, 9) or (N, 128, 9).

    channel_mean, channel_std :
        Optional standardization parameters.

    preprocessing_data_path :
        Optional path to processed dataset containing
        channel_mean and channel_std.

    Returns
    -------
    dict :
        Prediction results for a single sample.

    list :
        Prediction results for multiple samples.
    """

    # Load standardization parameters if not provided
    if channel_mean is None or channel_std is None:

        channel_mean, channel_std = (
            load_preprocessing_parameters(
                preprocessing_data_path
            )
        )

    # Prepare sensor input
    processed_samples = preprocess_sensor_data(
        samples,
        channel_mean,
        channel_std
    )

    # Run model prediction
    probabilities = model.predict(
        processed_samples,
        verbose=0
    )

    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 2 or probabilities.shape[1] != NUM_CLASSES:
        raise ValueError(
            "Unexpected model output shape: "
            f"{probabilities.shape}. "
            "Expected (N, 6)."
        )

    # Convert prediction results into dictionaries
    results = []

    for sample_probabilities in probabilities:

        predicted_index = int(
            np.argmax(sample_probabilities)
        )

        predicted_class = ACTIVITY_CLASSES[
            predicted_index
        ]

        confidence = float(
            sample_probabilities[predicted_index] * 100
        )

        class_probabilities = {
            activity: float(probability * 100)
            for activity, probability in zip(
                ACTIVITY_CLASSES,
                sample_probabilities
            )
        }

        results.append({
            "predicted_class": predicted_class,
            "predicted_index": predicted_index,
            "confidence": confidence,
            "probabilities": class_probabilities,
        })

    # Return a dictionary for a single sample
    if len(results) == 1:
        return results[0]

    # Return a list for multiple samples
    return results


# =========================================================
# 7. SIMPLE TEST
# =========================================================

if __name__ == "__main__":
    import numpy as np

    model = load_trained_model()
    channel_mean, channel_std = load_preprocessing_parameters()

    # Load original raw data
    data_path = PROJECT_ROOT / "uci_har_loaded_data.npz"
    data = np.load(data_path)

    print("\nAvailable data keys:", data.files)

    # Get one raw test sample
    X_test = data["X_test"]
    y_test = data["y_test"]

    sample = X_test[0]

    # Predict
    result = predict(
        model=model,
        samples=sample,
        channel_mean=channel_mean,
        channel_std=channel_std
    )

    print("\n" + "=" * 50)
    print("TEST PREDICTION")
    print("=" * 50)

    print("Actual label:", ACTIVITY_CLASSES[int(y_test[0])])
    print("Predicted:", result["predicted_class"])
    print("Confidence:", f'{result["confidence"]:.2f}%')

    print("\nProbability for each activity:")
    for activity, probability in result["probabilities"].items():
        print(f"{activity}: {probability:.2f}%")
