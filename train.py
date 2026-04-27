import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tempfile, shutil

# ──────────────────────────────────────────────
# 1. Configuration
# ──────────────────────────────────────────────
# Point this to your actual dataset folder
# We are removing "sample images" because your data is in the main project folder
# Change this back to include "sample images"
DATASET_PATH = os.path.join(os.path.dirname(__file__), "sample images", "chest-xray-dataset")

IMG_HEIGHT = 180
IMG_WIDTH  = 180
BATCH_SIZE = 32

def build_model():
    """Returns the CNN architecture used across all hospitals."""
    num_classes = 2
    model = keras.Sequential([
        layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.Conv2D(16, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes)
    ])
    model.compile(optimizer='adam', 
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), 
                  metrics=['accuracy'])
    return model

def load_local_hospital_data():
    """Helper to load data. Uses 'train' folder for both if 'test' is missing."""
    train_path = os.path.join(DATASET_PATH, "train")
    
    # Check if 'test' exists; if not, use 'train' so the code doesn't crash
    test_path = os.path.join(DATASET_PATH, "test")
    if not os.path.exists(test_path):
        print("⚠️ 'test' folder not found. Using 'train' folder for evaluation.")
        test_path = train_path

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_path,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )
    
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        test_path,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Convert to NumPy for the Flower Client
    def ds_to_numpy(ds):
        images, labels = [], []
        for img, lbl in ds:
            images.append(img.numpy())
            labels.append(lbl.numpy())
        return np.concatenate(images), np.concatenate(labels)

    x_train, y_train = ds_to_numpy(train_ds)
    x_test, y_test = ds_to_numpy(test_ds)
    return (x_train, y_train), (x_test, y_test)