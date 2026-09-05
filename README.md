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
├── DL_Final_Model.ipynb       # Model training notebook
└── requirements.txt
```

## Model

The classifier is a ResNet50 fine-tuned for crack severity classification:
**[resnet50-cracks-finetuned](https://huggingface.co/vibecoderss/resnet50-cracks-finetuned)** (HuggingFace).

See [`model/ModelCard.md`](model/ModelCard.md) for training data, metrics, and known limitations.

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
