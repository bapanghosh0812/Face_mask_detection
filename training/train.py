"""
Train the MaskGuard mask classifier (MobileNetV2 transfer learning, Keras 3).

Recommended: run on Google Colab with a free GPU (see training/MaskGuard_Training.ipynb).

Dataset layout (one folder per class):
    dataset/
      with_mask/     *.jpg
      without_mask/  *.jpg

Usage:
    python training/train.py --data dataset --epochs 12
Outputs (in --out, default training/output):
    mask_classifier.h5        Keras model
    mask_classifier.onnx      ready for MaskGuard (if h5py + onnx are installed)
    labels.json, report.txt, training_plot.png
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG = 224


def build_model(lr: float):
    import keras
    from keras import layers

    inputs = keras.Input((IMG, IMG, 3), name="pixels")  # already scaled to [-1, 1]
    # input_tensor keeps every layer flat, which the ONNX converter expects
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=inputs)
    base.trainable = False
    x = layers.GlobalAveragePooling2D(name="pool")(base.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    out = layers.Dense(1, activation="sigmoid", name="dense_1")(x)
    model = keras.Model(inputs, out, name="maskguard_classifier")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return model, base


def datasets(data_dir: str, batch: int, seed: int = 42):
    import tensorflow as tf

    common = dict(image_size=(IMG, IMG), batch_size=batch, label_mode="binary", seed=seed, validation_split=0.2)
    train = tf.keras.utils.image_dataset_from_directory(data_dir, subset="training", shuffle=True, **common)
    val = tf.keras.utils.image_dataset_from_directory(data_dir, subset="validation", shuffle=False, **common)
    class_names = train.class_names
    if len(class_names) != 2:
        sys.exit(f"Expected exactly 2 class folders, found {class_names}")

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.06),
        tf.keras.layers.RandomZoom((-0.1, 0.15)),
        tf.keras.layers.RandomTranslation(0.08, 0.08),
        tf.keras.layers.RandomContrast(0.25),
        tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    ])
    scale = lambda x: x / 127.5 - 1.0  # MobileNetV2 preprocessing (MaskGuard bakes this into ONNX)
    auto = tf.data.AUTOTUNE
    train = train.map(lambda x, y: (scale(aug(x, training=True)), y), num_parallel_calls=auto).prefetch(auto)
    val = val.map(lambda x, y: (scale(x), y), num_parallel_calls=auto).cache().prefetch(auto)
    return train, val, class_names


def class_weights(data_dir: str, class_names: list[str]) -> dict:
    counts = [sum(1 for p in (Path(data_dir) / c).rglob("*") if p.is_file()) for c in class_names]
    total = sum(counts)
    return {i: total / (2 * max(c, 1)) for i, c in enumerate(counts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default=str(ROOT / "training" / "output"))
    ap.add_argument("--epochs", type=int, default=12, help="total epochs (head + fine-tuning)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fine-tune-layers", type=int, default=40, help="top MobileNetV2 layers to unfreeze")
    a = ap.parse_args()

    import keras

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, val, class_names = datasets(a.data, a.batch)
    print("classes:", class_names)
    cw = class_weights(a.data, class_names)
    model, base = build_model(a.lr)

    head_epochs = max(1, a.epochs // 3)
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    h1 = model.fit(train, validation_data=val, epochs=head_epochs, class_weight=cw, callbacks=cb)

    # Phase 2: fine-tune the top of the backbone. BatchNorm stays frozen (inference mode).
    base.trainable = True
    for layer in base.layers[:-a.fine_tune_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(a.lr / 20), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    cb.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2))
    h2 = model.fit(train, validation_data=val, epochs=a.epochs, initial_epoch=len(h1.history["loss"]),
                   class_weight=cw, callbacks=cb)

    # ---- evaluation
    y_true = np.concatenate([y.numpy().ravel() for _, y in val])
    y_prob = model.predict(val, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    try:
        from sklearn.metrics import classification_report, confusion_matrix

        report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
        report += "\nConfusion matrix (rows = true, cols = predicted):\n" + str(confusion_matrix(y_true, y_pred))
    except ImportError:
        report = f"accuracy: {(y_pred == y_true).mean():.4f}"
    print(report)
    (out / "report.txt").write_text(report, encoding="utf-8")

    # ---- labels: sigmoid output is P(class_names[1]); MaskGuard wants [P(class0), P(class1)] names
    def to_label(name: str) -> str:
        n = name.lower().replace("-", "_").replace(" ", "_")
        return "no_mask" if ("without" in n or n.startswith("no")) else "mask"

    labels = [to_label(c) for c in class_names]
    if sorted(labels) != ["mask", "no_mask"]:
        sys.exit(f"Could not map folders {class_names} to mask/no_mask. Rename them to with_mask/without_mask.")
    (out / "labels.json").write_text(json.dumps({"class_names": class_names, "labels": labels}), encoding="utf-8")

    h5 = out / "mask_classifier.h5"
    model.save(h5)
    print("saved", h5)

    # ---- plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hist = {k: h1.history.get(k, []) + h2.history.get(k, []) for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k in ("loss", "val_loss"):
            ax[0].plot(hist[k], label=k)
        for k in ("accuracy", "val_accuracy"):
            ax[1].plot(hist[k], label=k)
        for x_ in ax:
            x_.axvline(len(h1.history["loss"]) - 0.5, color="#999", lw=1, ls=":")
            x_.legend()
            x_.set_xlabel("epoch")
        ax[0].set_title("Loss")
        ax[1].set_title("Accuracy")
        fig.tight_layout()
        fig.savefig(out / "training_plot.png", dpi=120)
    except ImportError:
        pass

    # ---- ONNX export (no TensorFlow needed for this step)
    onnx_path = out / "mask_classifier.onnx"
    cmd = [sys.executable, str(ROOT / "tools" / "keras_to_onnx.py"), str(h5), str(onnx_path), "--labels", *labels]
    print("\nconverting:", " ".join(cmd))
    if subprocess.run(cmd).returncode == 0:
        print(f"\nDone. Copy {onnx_path} to models/mask_classifier.onnx and restart MaskGuard.")
    else:
        print("\nONNX export failed (pip install h5py onnx). You can run the command above later.")


if __name__ == "__main__":
    main()
