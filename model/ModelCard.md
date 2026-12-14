# Model Card for ResNet50 Cracks Finetuned

## Model Details
- **Model Name:** ResNet50 Cracks Finetuned
- **Base Architecture:** ResNet50
- **Task:** Image Classification / Crack Analysis
- **Framework:** TensorFlow / Keras
- **Download:** [janit-b/resnet50-crack-severity](https://huggingface.co/janit-b/resnet50-crack-severity) (float32 `.h5`, loads with TensorFlow 2.10 to 2.21)

## Intended Use
This model is intended to analyze images of concrete cracks to determine severity. Working in conjunction with computer vision pipelines (e.g., Canny edge detection, Hough lines), the overall system evaluates the crack's attributes to predict structural risk.

## Training Data
Dataset: [Concrete Crack Images for Classification](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification?resource=download)

The dataset was processed with a custom augmentation and preprocessing pipeline. For example, before use, positive crack images were processed heavily including:
- Grayscale conversion
- Gaussian Blur
- Canny Edge detection
- K-Means Clustering on ResNet50 extracted features (using PCA for dimensionality reduction) to separate clusters of diverse crack distributions.

## Training
- ResNet50 with ImageNet weights, fine-tuned end to end, with a head of global average pooling, batch norm, dropout 0.5, Dense 256 (ReLU), dropout 0.4 and a 4-way softmax.
- 12 epochs, batch size 32, Adam (learning rate 1e-4), sparse categorical cross-entropy.
- Balanced class weights (total / (classes x class count)): Minor 4.77, Moderate 0.73, No_Crack 0.50, Severe 2.37.
- Latest run: RTX 3050 Ti (4 GB), TensorFlow 2.10, mixed precision.

## Metrics

### Severity labels (clustering)
- Features extracted were reduced to 100 components using PCA.
- Clustered using MiniBatchKMeans (K=3) offering a Silhouette Score of ~0.30, indicating overlapping yet distinct crack typologies.

### Classifier (validation split, 6,000 images)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| No_Crack | 1.00 | 1.00 | 1.00 |
| Minor | 0.75 | 0.89 | 0.81 |
| Moderate | 0.97 | 0.93 | 0.95 |
| Severe | 0.91 | 0.95 | 0.93 |

Overall accuracy 96.4%, macro F1 0.92. The first run reported 96.9% accuracy but had its class weights mapped to the wrong classes (see the README); its Minor recall was 0.73.

## Limitations and Biases
- The metrics come from a random validation split, not a separate test set, so they are optimistic.
- The severity labels come from clusters of ResNet50 features, so the metrics measure how well the model reproduces those clusters rather than an engineer's judgement. Most remaining errors are between Minor and Moderate, where the cluster boundary is approximate.
- The system heavily relies on proper preprocessing. Blur and edge parameters may need fine-tuning if the camera quality significantly varies.
- Training data is limited to specific types of concrete walls. Cracks on varied textures like painted walls or asphalt might yield unpredictable results.
