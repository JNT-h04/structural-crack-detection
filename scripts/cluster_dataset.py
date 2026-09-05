"""
Cluster the raw "Positive" crack images into visually distinct subtypes.

Pipeline:
  1. Extract ResNet50 (ImageNet) features for each image after a light
     grayscale -> Gaussian blur -> Canny edge preprocessing step.
  2. Reduce the feature space with PCA.
  3. Group the reduced features into clusters with MiniBatchKMeans.
  4. Copy each source image into Clustered_Output/Cluster_<id>/ so the
     clusters can be inspected and manually labelled.

Usage:
    python scripts/cluster_dataset.py --source "path/to/Positive" --output Clustered_Output --clusters 3
"""

import argparse
import os
import shutil

import cv2
import numpy as np
import tensorflow as tf
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model

IMG_SIZE = 224
BATCH_SIZE = 16


def preprocess_batch(batch_images):
    def process_image(img):
        img = img.numpy().astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        edges = cv2.Canny(img, 50, 150)
        return np.stack([edges] * 3, axis=-1)

    processed = tf.map_fn(
        lambda img: tf.py_function(process_image, [img], tf.uint8),
        batch_images,
        fn_output_signature=tf.uint8,
    )
    processed.set_shape((None, IMG_SIZE, IMG_SIZE, 3))
    processed = tf.cast(processed, tf.float32)
    return tf.keras.applications.resnet50.preprocess_input(processed)


def extract_features(source_dir):
    raw_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        source_dir,
        labels=None,
        class_names=["Positive"],
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    image_paths = raw_dataset.file_paths

    dataset = raw_dataset.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    pooled = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    feature_model = Model(inputs=base_model.input, outputs=pooled)

    features = feature_model.predict(dataset, verbose=1)
    return image_paths, features


def cluster_and_export(image_paths, features, n_clusters, output_dir):
    pca = PCA(n_components=100, random_state=42)
    features_pca = pca.fit_transform(features)

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=1000, random_state=42)
    clusters = kmeans.fit_predict(features_pca)
    score = silhouette_score(features_pca, clusters)
    print(f"Silhouette score: {score:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    for cluster_id in range(n_clusters):
        os.makedirs(os.path.join(output_dir, f"Cluster_{cluster_id}"), exist_ok=True)

    for img_path, cluster_id in zip(image_paths, clusters):
        img_name = os.path.basename(img_path)
        dst_path = os.path.join(output_dir, f"Cluster_{cluster_id}", img_name)
        shutil.copy(img_path, dst_path)

    return clusters, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Directory containing the raw 'Positive' crack images")
    parser.add_argument("--output", default="Clustered_Output", help="Directory to write clustered copies into")
    parser.add_argument("--clusters", type=int, default=3, help="Number of KMeans clusters")
    args = parser.parse_args()

    print("GPUs Available:", len(tf.config.list_physical_devices("GPU")))

    image_paths, features = extract_features(args.source)
    cluster_and_export(image_paths, features, args.clusters, args.output)


if __name__ == "__main__":
    main()
