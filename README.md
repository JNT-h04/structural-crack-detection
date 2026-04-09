# Crack Analysis Project

## Important Links & Dataset Modifications
- **Model Link:** [ResNet50 Cracks Finetuned](https://huggingface.co/vibecoderss/resnet50-cracks-finetuned)
- **Dataset:** [Concrete Crack Images for Classification](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification?resource=download)

**Note:** The dataset used for this project was not used exactly as is; it was augmented and clustered using PCA and MiniBatchKMeans to separate different crack classifications. The processing script for this was as follows:

```python
import tensorflow as tf
import numpy as np
import os
import cv2
import shutil
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

print("GPUs Available:", len(tf.config.list_physical_devices('GPU')))
strategy = tf.distribute.MirroredStrategy()
print("Using GPUs:", strategy.num_replicas_in_sync)

IMG_SIZE = 224
BATCH_SIZE = 16

raw_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "D:\Crack Dataset\Positive",
    labels=None,
    class_names=["Positive"],
    image_size=(224, 224),
    batch_size=16,
    shuffle=False
)
image_paths = raw_dataset.file_paths

def preprocess_batch(batch_images):
    def process_image(img):
        img = img.numpy().astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.GaussianBlur(img, (5,5), 0)
        edges = cv2.Canny(img, 50, 150)
        edges = np.stack([edges]*3, axis=-1)
        return edges

    processed = tf.map_fn(
        lambda img: tf.py_function(process_image, [img], tf.uint8),
        batch_images,
        fn_output_signature=tf.uint8
    )
    processed.set_shape((None, 224, 224, 3))
    processed = tf.cast(processed, tf.float32)
    processed = tf.keras.applications.resnet50.preprocess_input(processed)
    return processed

dataset = raw_dataset.map(
    lambda x: preprocess_batch(x),
    num_parallel_calls=tf.data.AUTOTUNE
)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

with strategy.scope():
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224,224,3)
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    model = Model(inputs=base_model.input, outputs=x)

features = model.predict(dataset, verbose=1)

pca = PCA(n_components=100, random_state=42)
features_pca = pca.fit_transform(features)

kmeans = MiniBatchKMeans(
    n_clusters=3,
    batch_size=1000,
    random_state=42
)
clusters = kmeans.fit_predict(features_pca)
score = silhouette_score(features_pca, clusters)

source_dir = "D:\Crack Dataset\Positive"
image_paths = sorted([
    os.path.join(source_dir, fname)
    for fname in os.listdir(source_dir)
])
output_dir = "Clustered_Output"
os.makedirs(output_dir, exist_ok=True)
for i in range(3):
    os.makedirs(os.path.join(output_dir, f"Cluster_{i}"), exist_ok=True)

for img_path, cluster_id in zip(image_paths, clusters):
    img_name = os.path.basename(img_path)
    dst_path = os.path.join(output_dir, f"Cluster_{cluster_id}", img_name)
    shutil.copy(img_path, dst_path)
```

## Running the Application
Ensure that the correct virtual environment is active. Install the required dependencies:
```bash
pip install -r requirements.txt
```

To run the Streamlit application:
```bash
cd website
streamlit run app.py
```
