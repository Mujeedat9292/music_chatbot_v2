"""
train_cnn.py — Music Instrument CNN Trainer
============================================
Run this script ONCE to train and save the CNN model.
It uses the music_instruments dataset (from archive.zip).

Usage:
    python train_cnn.py --data_dir /path/to/music_instruments --output_dir ./model_output

Requirements:
    pip install tensorflow pillow scikit-learn matplotlib numpy
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default='./music_instruments',
                    help='Path to dataset root containing class subdirectories')
parser.add_argument('--output_dir', type=str, default='./model_output',
                    help='Directory to save trained model and assets')
parser.add_argument('--img_size', type=int, default=128,
                    help='Image resize target (img_size x img_size)')
parser.add_argument('--epochs', type=int, default=20,
                    help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32,
                    help='Training batch size')
parser.add_argument('--test_split', type=float, default=0.2,
                    help='Fraction of data held out for testing')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ── Imports (delayed so argparse help works without TF) ──────────────────────
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json

print(f"TensorFlow version: {tf.__version__}")
print(f"Data directory   : {args.data_dir}")
print(f"Output directory : {args.output_dir}")

# ── 1. Load & preprocess data ─────────────────────────────────────────────────
IMG_SIZE = (args.img_size, args.img_size)

classes = sorted([
    d for d in os.listdir(args.data_dir)
    if os.path.isdir(os.path.join(args.data_dir, d))
])
print(f"\nFound {len(classes)} classes: {classes}")

X, y = [], []
for label_idx, cls in enumerate(classes):
    cls_dir = os.path.join(args.data_dir, cls)
    images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"  {cls:15s}: {len(images)} images")
    for img_name in images:
        img_path = os.path.join(cls_dir, img_name)
        try:
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
            arr = tf.keras.preprocessing.image.img_to_array(img)
            X.append(arr)
            y.append(label_idx)
        except Exception as e:
            print(f"    [skip] {img_name}: {e}")

X = np.array(X, dtype='float32') / 255.0          # Normalize to [0, 1]
y = np.array(y)
print(f"\nDataset shape: X={X.shape}, y={y.shape}")

# ── 2. Train/test split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=args.test_split, random_state=42, stratify=y
)
print(f"Train samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# ── 3. Data augmentation ──────────────────────────────────────────────────────
data_augmentation = keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name='data_augmentation')

# ── 4. Build CNN model (Extra: Transfer Learning with MobileNetV2) ────────────
num_classes = len(classes)

base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze pretrained weights initially

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = data_augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x * 255.0)  # MobileNetV2 expects [−1,1]
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs, outputs, name='MusicInstrumentCNN')
model.summary()

# ── 5. Phase 1: Train classification head ────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss')
]

print("\n=== Phase 1: Training classification head ===")
history1 = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=args.epochs,
    batch_size=args.batch_size,
    callbacks=callbacks,
    verbose=1
)

# ── 6. Phase 2: Fine-tune top layers of base model ───────────────────────────
base_model.trainable = True
# Only unfreeze top 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n=== Phase 2: Fine-tuning ===")
history2 = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=10,
    batch_size=args.batch_size,
    callbacks=callbacks,
    verbose=1
)

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
print("\n=== Test Set Evaluation ===")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}  |  Test Loss: {test_loss:.4f}")

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
report = classification_report(y_test, y_pred, target_names=classes)
print("\nClassification Report:\n")
print(report)

# Save classification report
with open(os.path.join(args.output_dir, 'evaluation_report.txt'), 'w') as f:
    f.write(f"Test Accuracy: {test_acc:.4f}\nTest Loss: {test_loss:.4f}\n\n")
    f.write(report)
print(f"Evaluation report saved.")

# ── 8. Plot training history ──────────────────────────────────────────────────
def combine_histories(h1, h2, key):
    return h1.history.get(key, []) + h2.history.get(key, [])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric, title in zip(axes, ['accuracy', 'loss'], ['Accuracy', 'Loss']):
    train_vals = combine_histories(history1, history2, metric)
    val_vals   = combine_histories(history1, history2, f'val_{metric}')
    ax.plot(train_vals, label=f'Train {title}')
    ax.plot(val_vals,   label=f'Val {title}')
    ax.set_title(f'Model {title}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(title)
    ax.legend()
plt.tight_layout()
plot_path = os.path.join(args.output_dir, 'training_history.png')
plt.savefig(plot_path)
print(f"Training plot saved to {plot_path}")

# ── 9. Confusion matrix ───────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(num_classes)); ax.set_xticklabels(classes, rotation=45, ha='right')
ax.set_yticks(range(num_classes)); ax.set_yticklabels(classes)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title('Confusion Matrix')
plt.colorbar(im, ax=ax)
for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
plt.tight_layout()
cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
plt.savefig(cm_path)
print(f"Confusion matrix saved to {cm_path}")

# ── 10. Save model & metadata ─────────────────────────────────────────────────
model_path = os.path.join(args.output_dir, 'music_cnn_model.h5')
model.save(model_path)
print(f"\nModel saved to {model_path}")

meta = {
    'classes': classes,
    'img_size': args.img_size,
    'test_accuracy': float(test_acc),
    'test_loss': float(test_loss),
    'num_classes': num_classes
}
meta_path = os.path.join(args.output_dir, 'model_metadata.json')
with open(meta_path, 'w') as f:
    json.dump(meta, f, indent=2)
print(f"Metadata saved to {meta_path}")

print("\n✅ Training complete! Use music_chatbot.py with the saved model.")
