from pathlib import Path

import numpy as np

CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary", "No Tumour"]
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "brain_tumour_efficientnet.keras"


def load_model(path: Path = MODEL_PATH):
    if not path.is_file():
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def predict(model, batch: np.ndarray) -> tuple[int, float, np.ndarray]:
    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    if probabilities.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(probabilities)):
        raise ValueError("The model returned invalid class scores.")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-3):
        raise ValueError("The model returned scores that cannot be interpreted as probabilities.")
    index = int(np.argmax(probabilities))
    return index, float(probabilities[index]), probabilities


def gradcam(model, batch: np.ndarray, class_index: int) -> np.ndarray:
    """Return a normalized Grad-CAM map from the final convolutional layer."""
    import tensorflow as tf

    base = model.get_layer("efficientnetb0")
    with tf.GradientTape() as tape:
        # Call the backbone and classifier head in sequence so the gradient tape
        # sees a single connected graph. `base.output` belongs to the nested
        # backbone graph in Keras 3 and is not a valid outer-model intermediate.
        conv_output = base(batch, training=False)
        predictions = conv_output
        base_index = model.layers.index(base)
        for layer in model.layers[base_index + 1:]:
            try:
                predictions = layer(predictions, training=False)
            except TypeError:
                predictions = layer(predictions)
        score = predictions[:, class_index]
    gradients = tape.gradient(score, conv_output)
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    cam = tf.reduce_sum(conv_output[0] * weights[0], axis=-1)
    cam = tf.maximum(cam, 0)
    maximum = tf.reduce_max(cam)
    if float(maximum.numpy()) <= 1e-8:
        return np.zeros(cam.shape, dtype=np.float32)
    return (cam / maximum).numpy()
