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

# predict.py is stored in the src/ folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =========================================================
# 2. FIND MODEL AND LOAD PREPROCESSING PARAMETERS
# =========================================================

def find_model_path():
    """Find the trained Keras model in common project locations."""

    candidates = [
        PROJECT_ROOT / "models" / "best_model.keras",
        PROJECT_ROOT / "best_model.keras",
        PROJECT_ROOT / "model_outputs" / "best_model.keras",
        PROJECT_ROOT / "models" / "best_har_cnn.keras",
        PROJECT_ROOT / "model_outputs" / "best_har_cnn.keras",
    ]

    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Trained model not found. Please place best_model.keras "
        "inside the project's models/ folder."
    )


def load_preprocessing_parameters():
    """
    Load the training-set standardization parameters.

    Required files:
        preprocessing/channel_mean.npy
        preprocessing/channel_std.npy
    """

    preprocessing_dir = PROJECT_ROOT / "preprocessing"
    mean_path = preprocessing_dir / "channel_mean.npy"
    std_path = preprocessing_dir / "channel_std.npy"

    if not mean_path.is_file():
        raise FileNotFoundError(
            f"Preprocessing mean file not found: {mean_path}"
        )

    if not std_path.is_file():
        raise FileNotFoundError(
            f"Preprocessing standard deviation file not found: {std_path}"
        )

    channel_mean = np.load(mean_path).astype(np.float32)
    channel_std = np.load(std_path).astype(np.float32)

    if channel_mean.shape != (9,):
        raise ValueError(
            f"Invalid channel_mean shape: {channel_mean.shape}. Expected (9,)."
        )

    if channel_std.shape != (9,):
        raise ValueError(
            f"Invalid channel_std shape: {channel_std.shape}. Expected (9,)."
        )

    if not np.isfinite(channel_mean).all():
        raise ValueError("channel_mean contains NaN or infinite values.")

    if not np.isfinite(channel_std).all():
        raise ValueError("channel_std contains NaN or infinite values.")

    if np.any(channel_std < 0):
        raise ValueError("channel_std cannot contain negative values.")

    # Prevent division by zero.
    channel_std[channel_std == 0] = 1.0

    return channel_mean, channel_std


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

def load_trained_model(checkpoint_path=None):
    """
    Load the existing trained Keras model.

    Args:
        checkpoint_path: Optional custom model path.

    Returns:
        A loaded tensorflow.keras.Model.
    """

    if checkpoint_path is None:
        checkpoint_path = find_model_path()

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {checkpoint_path}"
        )

    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    # Verify that the model matches this project's expected dimensions.
    expected_input = (None, 128, 9)
    expected_output = (None, NUM_CLASSES)

    if tuple(model.input_shape) != expected_input:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}. "
            f"Expected {expected_input}."
        )

    if tuple(model.output_shape) != expected_output:
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}. "
            f"Expected {expected_output}."
        )

    print(f"Model loaded successfully: {checkpoint_path}")

    return model


# =========================================================
# 4. PREPROCESS SENSOR INPUT
# =========================================================

def preprocess_sensor_data(samples, channel_mean, channel_std):
    """
    Validate and standardize sensor data.

    Accepted input shapes:
        (128, 9)       One sample
        (N, 128, 9)    Multiple samples

    Returns:
        Standardized data with shape (N, 128, 9).
    """

    samples = np.asarray(samples, dtype=np.float32)
    channel_mean = np.asarray(channel_mean, dtype=np.float32)
    channel_std = np.asarray(channel_std, dtype=np.float32)

    if channel_mean.shape != (9,) or channel_std.shape != (9,):
        raise ValueError(
            "channel_mean and channel_std must both have shape (9,)."
        )

    if not np.isfinite(channel_mean).all():
        raise ValueError("channel_mean contains invalid values.")

    if not np.isfinite(channel_std).all():
        raise ValueError("channel_std contains invalid values.")

    if np.any(channel_std < 0):
        raise ValueError("channel_std cannot contain negative values.")

    channel_std = channel_std.copy()
    channel_std[channel_std == 0] = 1.0

    # Add a batch dimension when a single sample is provided.
    if samples.shape == INPUT_SHAPE:
        samples = np.expand_dims(samples, axis=0)

    if samples.ndim != 3 or samples.shape[1:] != INPUT_SHAPE:
        raise ValueError(
            "Incorrect sensor input shape. Expected (128, 9) or "
            f"(N, 128, 9), but received {samples.shape}."
        )

    if samples.shape[0] == 0:
        raise ValueError("No sensor samples were provided.")

    if not np.isfinite(samples).all():
        raise ValueError("Sensor data contains NaN or infinite values.")

    # Use exactly the same channel-wise parameters as model training.
    samples = (
        samples - channel_mean.reshape(1, 1, 9)
    ) / channel_std.reshape(1, 1, 9)

    return samples.astype(np.float32)


# =========================================================
# 5. PREDICTION
# =========================================================

def predict(model, samples, channel_mean=None, channel_std=None):
    """
    Predict human activities from sensor data.

    Args:
        model: Loaded Keras model.
        samples: Sensor data with shape (128, 9) or (N, 128, 9).
        channel_mean: Training-set channel means, shape (9,).
        channel_std: Training-set channel standard deviations, shape (9,).

    Returns:
        A dictionary for one sample, or a list of dictionaries
        for multiple samples.
    """

    # Load saved parameters if either parameter was not supplied.
    if channel_mean is None or channel_std is None:
        saved_mean, saved_std = load_preprocessing_parameters()

        if channel_mean is None:
            channel_mean = saved_mean

        if channel_std is None:
            channel_std = saved_std

    processed_samples = preprocess_sensor_data(
        samples,
        channel_mean,
        channel_std
    )

    probabilities = model.predict(
        processed_samples,
        verbose=0
    )

    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 2 or probabilities.shape[1] != NUM_CLASSES:
        raise ValueError(
            "Unexpected model output shape: "
            f"{probabilities.shape}. Expected (N, {NUM_CLASSES})."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("The model returned invalid prediction values.")

    results = []

    for sample_probabilities in probabilities:
        predicted_index = int(np.argmax(sample_probabilities))
        predicted_class = ACTIVITY_CLASSES[predicted_index]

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

    # Keep the original interface behaviour for a single sample.
    if len(results) == 1:
        return results[0]

    return results


# =========================================================
# 6. RESOURCE CHECK
# =========================================================

if __name__ == "__main__":
    print("=" * 55)
    print("HUMAN ACTIVITY RECOGNITION - RESOURCE CHECK")
    print("=" * 55)

    model = load_trained_model()
    channel_mean, channel_std = load_preprocessing_parameters()

    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
    print("Channel mean shape:", channel_mean.shape)
    print("Channel std shape:", channel_std.shape)
    print("All resources loaded successfully.")
