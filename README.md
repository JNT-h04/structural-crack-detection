# Structural Crack Detection

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Framework](https://img.shields.io/badge/framework-TensorFlow%20%2F%20Streamlit-orange)

A computer-vision pipeline that analyzes photos of concrete cracks and estimates their **severity, age, likely cause, and intensity**, served through an interactive Streamlit app.

A fine-tuned ResNet50 classifier predicts crack severity (`No_Crack`, `Minor`, `Moderate`, `Severe`), while a classical CV pipeline (Canny edge detection + Hough line analysis) estimates crack age, orientation, and probable cause.

## Features

- 📤 Upload a crack photo and get an instant analysis
- 🧠 Severity classification via a fine-tuned ResNet50 model
- 🔎 Edge-based intensity map and crack-age estimation
- 📐 Hough-line based cause/orientation analysis (structural stress, overloading, shrinkage/thermal)

## Project Structure

```
├── website/
│   └── app.py                 # Streamlit application
├── model/
│   └── ModelCard.md           # Model details, training data, metrics, limitations
├── scripts/
│   └── cluster_dataset.py     # Dataset preprocessing / clustering utility (see below)
├── results/                   # Metrics, curves and the executed notebook of the latest training run
├── DL_Final_Model.ipynb       # Model training notebook (Colab)
└── requirements.txt
```

## Model

The classifier is a ResNet50 fine-tuned for crack severity classification:
**[resnet50-cracks-finetuned](https://huggingface.co/vibecoderss/resnet50-cracks-finetuned)** (HuggingFace).

See [`model/ModelCard.md`](model/ModelCard.md) for training data, metrics, and known limitations.

> The hosted model above comes from the first training run, before the class-weight fix described below. The retrained model is not uploaded yet.

## Results

Validation split (20%, seed 42) of 30,000 images, 6,000 of them held out for validation:

| Class | Val images | Precision | Recall | F1 |
|---|---|---|---|---|
| No_Crack | 3,016 | 1.00 | 1.00 | 1.00 |
| Minor | 302 | 0.75 | 0.89 | 0.81 |
| Moderate | 1,997 | 0.97 | 0.93 | 0.95 |
| Severe | 685 | 0.91 | 0.95 | 0.93 |
| **Overall accuracy** | 6,000 | | | **96.4%** |

The full classification report, confusion matrix, training curves and the executed notebook are in [`results/`](results/).

### Fixing the class weights

The first version of the notebook built its class weights in `os.listdir` order (Moderate, Severe, No_Crack, Minor), but `image_dataset_from_directory` numbers the classes alphabetically (Minor, Moderate, No_Crack, Severe). Every weight landed on the wrong class: Minor, the rarest class, got the smallest weight (0.73) instead of the largest (4.77). The notebook now counts the images in Keras's class order and checks each weight against its own folder before training.

Retraining with the correct weights changed the results like this:

| | First run (wrong weights) | Fixed weights |
|---|---|---|
| Minor recall | 0.73 | **0.89** |
| Severe recall | 0.90 | **0.95** |
| Minor precision | 0.96 | 0.75 |
| Overall accuracy | 96.9% | 96.4% |

The model now misses far fewer minor and severe cracks. In exchange it labels more moderate cracks as minor, so minor precision falls and overall accuracy drops by half a point. For an inspection aid, missing a crack is the more costly mistake, so the fixed model is the better one.

A second, smaller fix: a loop meant to fine-tune only the last 30 ResNet50 layers did nothing, because every layer was already trainable. The whole network was being fine-tuned, so the notebook now says that explicitly (`base_model.trainable = True`).

### How the latest run was trained

12 epochs, batch size 32, Adam at 1e-4, on an RTX 3050 Ti laptop GPU (4 GB) with TensorFlow 2.10. To fit in 4 GB it used mixed precision (float16 compute, float32 weights and output layer); otherwise it is the same notebook. The local copy of the dataset has 30,000 images (15,000 No_Crack) where the Colab copy has 30,015, so the validation split differs slightly from the first run.

## Dataset Preparation

Training images ([Concrete Crack Images for Classification](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification?resource=download)) were not used as-is — they were first clustered into visually distinct crack subtypes using ResNet50 feature extraction, PCA, and MiniBatchKMeans, so each subtype could be reviewed and labeled separately before training. That preprocessing step lives in [`scripts/cluster_dataset.py`](scripts/cluster_dataset.py):

```bash
python scripts/cluster_dataset.py --source "path/to/Positive" --output Clustered_Output --clusters 3
```

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the fine-tuned model from [HuggingFace](https://huggingface.co/vibecoderss/resnet50-cracks-finetuned) and place it at `model/final_model.h5`.
3. Run the app:
   ```bash
   cd website
   streamlit run app.py
   ```

## License

This project is licensed under the [MIT License](LICENSE).
