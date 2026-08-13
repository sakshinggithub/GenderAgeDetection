import os
import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
import importlib
from sklearn.model_selection import train_test_split

tf = importlib.import_module("tensorflow")
layers = importlib.import_module("tensorflow.keras.layers")
models = importlib.import_module("tensorflow.keras.models")
MobilenetModule = importlib.import_module("tensorflow.keras.applications.mobilenet_v2")
VggModule = importlib.import_module("tensorflow.keras.applications.vgg16")
MobileNetV2 = MobilenetModule.MobileNetV2
VGG16 = VggModule.VGG16
mobilenet_preprocess = MobilenetModule.preprocess_input
vgg_preprocess = VggModule.preprocess_input


# ----------------------------
# Configuration (Beginner Friendly)
# ----------------------------
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Paths expected by default:
# Option A (recommended for your shared UTKFace-style dataset):
# dataset/
#   <age>_<gender>_<race>_*.jpg
#   e.g. 25_1_2_20170116174525125.jpg.chip.jpg
#
# Option B (custom labels):
# dataset/
#   images/
#   labels.csv
# labels.csv columns: image, age, gender
# - image: filename in dataset/images or path under dataset
# - age: number (e.g., 23)
# - gender: 0 for Male, 1 for Female
DEFAULT_DATA_DIR = "dataset"
DEFAULT_MODEL_PATH = "gender_age_model.h5"
DEFAULT_THRESHOLD_PATH = "gender_threshold.json"


def parse_utkface_labels(filename: str) -> Tuple[float, float]:
    """Extract (age, gender) from UTKFace-like filename format."""
    parts = Path(filename).name.split("_")
    if len(parts) < 2:
        raise ValueError("Filename does not match UTKFace pattern.")

    age = float(parts[0])
    gender = float(parts[1])

    if gender not in (0.0, 1.0):
        raise ValueError("Gender value must be 0 or 1.")

    return age, gender


def load_labels(data_dir: str) -> pd.DataFrame:
    """
    Load labels from either:
    1) labels.csv (if present), or
    2) UTKFace-style filenames in the dataset folder.
    """
    labels_path = Path(data_dir) / "labels.csv"
    if labels_path.exists():
        df = pd.read_csv(labels_path)
        required_cols = {"image", "age", "gender"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"labels.csv missing required columns: {missing}")

        # Keep only rows with valid files and non-null labels.
        images_dir = Path(data_dir) / "images"
        df = df.dropna(subset=["image", "age", "gender"]).copy()

        def resolve_image_path(img_name: str) -> str:
            img_name = str(img_name)
            candidate_a = images_dir / img_name
            candidate_b = Path(data_dir) / img_name
            if candidate_a.exists():
                return str(candidate_a)
            return str(candidate_b)

        df["image_path"] = df["image"].apply(resolve_image_path)
        df = df[df["image_path"].apply(lambda p: Path(p).exists())].copy()

        # Basic cleanup and datatype conversion.
        df["age"] = df["age"].astype("float32")
        df["gender"] = df["gender"].astype("float32")

        if df.empty:
            raise ValueError("No valid rows found in labels.csv after filtering.")

        return df[["image_path", "age", "gender"]]

    # UTKFace-style fallback: parse labels directly from image filenames.
    root = Path(data_dir)
    image_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        image_files.extend(root.glob(ext))

    # Also support dataset/images if images are nested there.
    nested_images = root / "images"
    if nested_images.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            image_files.extend(nested_images.glob(ext))

    rows = []
    skipped = 0
    for img_path in image_files:
        try:
            age, gender = parse_utkface_labels(img_path.name)
            rows.append(
                {
                    "image_path": str(img_path),
                    "age": np.float32(age),
                    "gender": np.float32(gender),
                }
            )
        except Exception:
            skipped += 1

    if not rows:
        raise ValueError(
            "No training images found. Add labels.csv or use UTKFace-style filenames."
        )

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} samples from filename labels. Skipped: {skipped}")
    return df


def get_base_and_preprocess(base_model_name: str):
    """Return selected pretrained backbone and matching preprocess function."""
    name = base_model_name.lower()

    if name == "mobilenetv2":
        base = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        )
        return base, mobilenet_preprocess

    if name == "vgg16":
        base = VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        )
        return base, vgg_preprocess

    raise ValueError("base_model_name must be 'MobileNetV2' or 'VGG16'.")


def decode_and_resize(image_path: Any, age: Any, gender: Any):
    """Read image from path and resize to model input size."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)
    return img, age, gender


def make_dataset(
    image_paths: np.ndarray,
    ages: np.ndarray,
    genders: np.ndarray,
    preprocess_fn,
    training: bool,
) -> Any:
    """Create a performant tf.data pipeline for multi-output training."""
    ds = tf.data.Dataset.from_tensor_slices((image_paths, ages, genders))

    if training:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=SEED)

    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)

    # Simple augmentation for better generalization.
    if training:
        augment = tf.keras.Sequential(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.08),
                layers.RandomZoom(0.1),
            ],
            name="augmentation",
        )

        def apply_aug(img, age, gender):
            img = augment(img, training=True)
            return img, age, gender

        ds = ds.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    def format_for_model(img, age, gender):
        img = preprocess_fn(img)
        return img, {
            "age_output": tf.expand_dims(age, axis=-1),
            "gender_output": tf.expand_dims(gender, axis=-1),
        }

    ds = ds.map(format_for_model, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(base_model_name: str = "MobileNetV2") -> Any:
    """Build transfer learning model with separate age and gender heads."""
    base_model, _ = get_base_and_preprocess(base_model_name)

    # Freeze pretrained backbone for initial training phase.
    base_model.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="image_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.35)(x)

    # Age head (regression)
    age_branch = layers.Dense(64, activation="relu")(x)
    age_output = layers.Dense(1, activation="linear", name="age_output")(age_branch)

    # Gender head (binary classification)
    gender_branch = layers.Dense(64, activation="relu")(x)
    gender_output = layers.Dense(1, activation="sigmoid", name="gender_output")(gender_branch)

    model = models.Model(inputs=inputs, outputs=[age_output, gender_output], name="gender_age_model")
    return model


def compile_model(model: Any, learning_rate: float = 1e-3) -> None:
    """Compile model with proper losses for multi-task learning."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "age_output": tf.keras.losses.Huber(delta=5.0),
            "gender_output": "binary_crossentropy",
        },
        metrics={
            "age_output": ["mae"],
            "gender_output": ["accuracy"],
        },
        loss_weights={
            "age_output": 1.3,
            "gender_output": 1.0,
        },
    )


def train(
    data_dir: str = DEFAULT_DATA_DIR,
    base_model_name: str = "MobileNetV2",
    initial_epochs: int = 10,
    fine_tune_epochs: int = 8,
    model_out_path: str = DEFAULT_MODEL_PATH,
    threshold_out_path: str = DEFAULT_THRESHOLD_PATH,
) -> Any:
    """
    Train model in two stages:
    1) Frozen backbone (transfer learning)
    2) Partial unfreezing (fine-tuning)
    """
    df = load_labels(data_dir)

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True)

    _, preprocess_fn = get_base_and_preprocess(base_model_name)

    train_ds = make_dataset(
        train_df["image_path"].values,
        train_df["age"].values,
        train_df["gender"].values,
        preprocess_fn=preprocess_fn,
        training=True,
    )

    val_ds = make_dataset(
        val_df["image_path"].values,
        val_df["age"].values,
        val_df["gender"].values,
        preprocess_fn=preprocess_fn,
        training=False,
    )

    model = build_model(base_model_name)
    compile_model(model, learning_rate=1e-3)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_out_path,
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    print("\nStage 1: Training with frozen base model...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epochs,
        callbacks=callbacks,
    )

    # Stage 2: Fine-tune upper layers of backbone.
    print("\nStage 2: Fine-tuning top backbone layers...")
    backbone = model.layers[1]  # Base CNN model inside the functional model
    backbone.trainable = True

    # Freeze lower layers, unfreeze upper layers only.
    fine_tune_at = int(len(backbone.layers) * 0.7)
    for layer in backbone.layers[:fine_tune_at]:
        layer.trainable = False

    compile_model(model, learning_rate=1e-5)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=initial_epochs + fine_tune_epochs,
        initial_epoch=initial_epochs,
        callbacks=callbacks,
    )

    model.save(model_out_path)

    # Calibrate the gender decision threshold on validation data.
    gender_true = []
    gender_prob = []
    for _, targets in val_ds:
        preds = model.predict(_, verbose=0)
        gender_true.extend(np.array(targets["gender_output"]).reshape(-1).tolist())
        gender_prob.extend(np.array(preds[1]).reshape(-1).tolist())

    best_threshold = 0.5
    best_accuracy = -1.0
    y_true = np.array(gender_true).astype(int)
    y_prob = np.array(gender_prob)
    for threshold in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= threshold).astype(int)
        accuracy = float((y_pred == y_true).mean())
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(round(threshold, 2))

    with open(threshold_out_path, "w", encoding="utf-8") as threshold_file:
        json.dump({"gender_threshold": best_threshold, "validation_accuracy": best_accuracy}, threshold_file)

    print(f"\nTraining complete. Saved model to: {model_out_path}")
    print(f"Saved gender threshold to: {threshold_out_path} (threshold={best_threshold}, val_acc={best_accuracy:.4f})")
    return model


if __name__ == "__main__":
    # Quick start examples:
    # python train_transfer_learning.py
    # python train_transfer_learning.py --base vgg16
    import argparse

    parser = argparse.ArgumentParser(description="Train age+gender model with transfer learning.")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR, help="Path to dataset folder")
    parser.add_argument(
        "--base",
        type=str,
        default="mobilenetv2",
        choices=["mobilenetv2", "vgg16"],
        help="Backbone model",
    )
    parser.add_argument("--initial_epochs", type=int, default=10)
    parser.add_argument("--fine_tune_epochs", type=int, default=8)
    parser.add_argument("--out", type=str, default=DEFAULT_MODEL_PATH, help="Output model path")

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        base_model_name=args.base,
        initial_epochs=args.initial_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        model_out_path=args.out,
    )
