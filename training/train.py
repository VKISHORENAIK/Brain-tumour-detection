"""Train and evaluate EfficientNetB0 on the local four-class MRI dataset."""
import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
MODEL_OUT = ROOT / "models" / "brain_tumour_efficientnet.keras"
REPORTS = ROOT / "reports"
CLASSES = ["Glioma", "Meningioma", "Pituitary", "No Tumour"]
CLASS_DIRS = {"glioma": 0, "meningioma": 1, "pituitary": 2, "notumor": 3}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def gather(split: str, root: Path):
    """Read known folders, skip corrupt files, and collapse byte-identical copies."""
    records, duplicate_groups = [], defaultdict(list)
    for folder, class_index in CLASS_DIRS.items():
        path = root / split / folder
        if not path.is_dir():
            raise FileNotFoundError(f"Required category folder not found: {path}")
        for file in sorted(path.iterdir()):
            if not file.is_file() or file.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(file) as image:
                    image.verify()
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
            except Exception as exc:
                print(f"Skipping corrupt image {file}: {exc}")
                continue
            duplicate_groups[digest].append((str(file), class_index))
    for digest, copies in duplicate_groups.items():
        labels = {item[1] for item in copies}
        if len(labels) > 1:
            raise ValueError(f"Byte-identical images have conflicting labels: {[item[0] for item in copies]}")
        # Keep only one canonical copy so augmented byte-identical duplicates do
        # not over-weight a class or inflate held-out metrics.
        records.append((copies[0][0], copies[0][1], digest))
    if {record[1] for record in records} != set(range(4)):
        raise ValueError(f"Split {split} does not contain all four usable classes.")
    return records, sum(len(copies) - 1 for copies in duplicate_groups.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.fine_tune_epochs < 0:
        raise ValueError("epochs/batch-size must be positive and fine-tune-epochs cannot be negative")

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    train_records, train_duplicates = gather("Training", args.dataset)
    test_records, test_duplicates = gather("Testing", args.dataset)
    train_hashes = {record[2] for record in train_records}
    test_hashes = {record[2] for record in test_records}
    leakage = train_hashes & test_hashes
    if leakage:
        raise ValueError(f"Found {len(leakage)} exact duplicate image(s) across Training and Testing; refusing a leaky evaluation.")

    labels = np.asarray([record[1] for record in train_records], dtype=np.int32)
    groups = np.asarray([record[2] for record in train_records])
    # One fold of 5 gives an approximately 80/20 class-stratified validation split;
    # `groups` ensures duplicate copies (already collapsed) cannot cross the split.
    train_idx, val_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed).split(
        np.zeros(len(train_records)), labels, groups))
    train_paths = np.asarray([record[0] for record in train_records])
    test_paths = np.asarray([record[0] for record in test_records])
    test_labels = np.asarray([record[1] for record in test_records], dtype=np.int32)

    audit = {"raw_training_images": len(train_records) + train_duplicates,
             "unique_training_images": len(train_records), "duplicates_removed_from_training": train_duplicates,
             "raw_testing_images": len(test_records) + test_duplicates,
             "unique_testing_images": len(test_records), "duplicates_removed_from_testing": test_duplicates,
             "training_images": len(train_idx), "validation_images": len(val_idx),
             "class_distribution_unique_training": {CLASSES[i]: int(np.sum(labels == i)) for i in range(4)},
             "cross_split_exact_duplicates": 0, "seed": args.seed}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "training_data_summary.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)

    def make_dataset(paths, targets, training):
        ds = tf.data.Dataset.from_tensor_slices((paths, targets))
        if training:
            ds = ds.shuffle(len(paths), seed=args.seed, reshuffle_each_iteration=True)
        def load_image(path, label):
            contents = tf.io.read_file(path)
            image = tf.io.decode_image(contents, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, (224, 224), antialias=True)
            return tf.cast(image, tf.float32), label
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            augmentation = tf.keras.Sequential([
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.08),
                tf.keras.layers.RandomContrast(0.1),
            ])
            ds = ds.map(lambda image, label: (augmentation(image, training=True), label),
                        num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    y_train = labels[train_idx]
    y_val = labels[val_idx]
    training_ds = make_dataset(train_paths[train_idx], y_train, True)
    validation_ds = make_dataset(train_paths[val_idx], y_val, False)
    testing_ds = make_dataset(test_paths, test_labels, False)

    backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights=args.weights,
                                                    input_shape=(224, 224, 3), name="efficientnetb0")
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3), name="mri_rgb_224")
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.Dropout(0.3, name="classifier_dropout")(features)
    outputs = tf.keras.layers.Dense(4, activation="softmax", name="class_probabilities")(features)
    model = tf.keras.Model(inputs, outputs, name="brain_tumour_efficientnetb0")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(MODEL_OUT), monitor="val_loss", save_best_only=True),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.25)]
    history = model.fit(training_ds, validation_data=validation_ds, epochs=args.epochs,
                        callbacks=callbacks, verbose=1)
    if args.fine_tune_epochs:
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(training_ds, validation_data=validation_ds, epochs=args.fine_tune_epochs,
                  callbacks=callbacks, verbose=1)

    best = tf.keras.models.load_model(MODEL_OUT, compile=False)
    probabilities = best.predict(testing_ds, verbose=1)
    predictions = np.argmax(probabilities, axis=1)
    report_text = classification_report(test_labels, predictions, target_names=CLASSES, zero_division=0)
    report_json = classification_report(test_labels, predictions, target_names=CLASSES,
                                        output_dict=True, zero_division=0)
    (REPORTS / "classification_report.txt").write_text(report_text)
    (REPORTS / "classification_report.json").write_text(json.dumps(report_json, indent=2))
    (REPORTS / "test_predictions.csv").write_text("path,true_label,predicted_label,confidence\n" + "".join(
        f'"{path}",{CLASSES[int(true)]},{CLASSES[int(pred)]},{probabilities[i, pred]:.8f}\n'
        for i, (path, true, pred) in enumerate(zip(test_paths, test_labels, predictions))))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix(test_labels, predictions, labels=range(4)),
                           display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=25)
    ax.set_title("Held-out Testing Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ("accuracy", "val_accuracy"):
        if metric in history.history:
            ax.plot(history.history[metric], label=metric.replace("_", " ").title())
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / "training_accuracy.png", dpi=160); plt.close(fig)
    print("Held-out Testing classification report:\n" + report_text)
    print(f"Saved trained model to {MODEL_OUT}")
    print(f"Saved evaluation artifacts to {REPORTS}")


if __name__ == "__main__":
    main()
