"""Train a transfer-learning DR classifier on the APTOS 2019 dataset.

Expected files (datasets are intentionally not included):
  dataset/aptos2019/train.csv with id and diagnosis columns
  dataset/aptos2019/images/<id>.(png|jpg|jpeg)

The script writes measured metrics and the best model to backend/models/.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
BACKBONES = {"ResNet50": tf.keras.applications.ResNet50, "DenseNet121": tf.keras.applications.DenseNet121, "EfficientNet-B0": tf.keras.applications.EfficientNetB0, "SqueezeNet": tf.keras.applications.MobileNetV3Small}


def build_model(name):
    backbone = BACKBONES[name](include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    backbone.trainable = False
    inputs = tf.keras.Input((224, 224, 3)); x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x); x = tf.keras.layers.Dropout(.35)(x)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def load_frame(csv_path, image_dir):
    frame = pd.read_csv(csv_path)
    required = {"id", "diagnosis"}
    if not required.issubset(frame.columns): raise ValueError("train.csv must contain id and diagnosis columns")
    paths = []
    for value in frame.id:
        paths.append(next((str(Path(image_dir) / f"{value}{ext}") for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG") if (Path(image_dir) / f"{value}{ext}").exists()), None))
    frame["path"] = paths
    return frame.dropna(subset=["path"]).assign(diagnosis=lambda data: data.diagnosis.astype(int))


def dataset(frame, training):
    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, (224, 224)); image = tf.cast(image, tf.float32) / 255
        if training: image = tf.image.random_flip_left_right(image); image = tf.image.random_brightness(image, .12)
        return image, tf.one_hot(label, 5)
    result = tf.data.Dataset.from_tensor_slices((frame.path.values, frame.diagnosis.values)).map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    return result.shuffle(len(frame)) if training else result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--model", choices=BACKBONES, default="EfficientNet-B0"); parser.add_argument("--epochs", type=int, default=15); parser.add_argument("--csv", default="dataset/aptos2019/train.csv"); parser.add_argument("--images", default="dataset/aptos2019/images"); args = parser.parse_args()
    frame = load_frame(args.csv, args.images)
    train, validation = train_test_split(frame, test_size=.2, random_state=42, stratify=frame.diagnosis)
    weights = compute_class_weight("balanced", classes=np.arange(5), y=train.diagnosis); class_weights = dict(enumerate(weights))
    train_ds = dataset(train, True).batch(16).prefetch(tf.data.AUTOTUNE); val_ds = dataset(validation, False).batch(16).prefetch(tf.data.AUTOTUNE)
    model = build_model(args.model); model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    output = Path("backend/models"); output.mkdir(parents=True, exist_ok=True)
    model_path = output / f"ruraldr_{args.model.lower().replace('-', '')}.keras"
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weights, callbacks=[tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2)])
    probabilities = model.predict(val_ds); y_true = validation.diagnosis.to_numpy(); y_pred = probabilities.argmax(axis=1)
    metrics = {"model": args.model, "accuracy": float((y_true == y_pred).mean()), "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), "classification_report": classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True), "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(), "note": "Measured on the supplied validation split; not clinical validation."}
    (output / f"metrics_{args.model.lower().replace('-', '')}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__": main()
