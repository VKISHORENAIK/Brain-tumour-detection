# Brain Tumour Detection and MRI Analysis System

A modular college project that demonstrates four-class brain MRI image classification with Streamlit, TensorFlow/Keras EfficientNetB0, and Grad-CAM. **This is an educational demonstration, not a medical device. It cannot diagnose or rule out disease.** A qualified medical professional must interpret medical images.

## Features

- Professional dashboard with Home, MRI Analysis, About, Model Information, and Model Performance pages.
- JPG/JPEG/PNG validation, dimension and quality checks, and safe handling when no model exists.
- EfficientNetB0 transfer learning for Glioma, Meningioma, Pituitary, and No Tumour.
- Actual model softmax scores, explicit uncertainty warnings, and Grad-CAM overlays.
- Grad-CAM is a coarse explanation of model influence. It is **not tumour segmentation**.
- Downloadable two-page PDF reports containing the actual prediction, image, Grad-CAM, class scores, and limitations.
- Model performance page reads the saved held-out metrics and confusion matrix.
- Reproducible training, exact duplicate checks, leakage checks, and evaluation artifacts.

## Project layout

```text
app/                 Streamlit interface
models/              Trained Keras checkpoint (created by training)
training/            Dataset preparation and training scripts
utils/               Image validation, prediction, and Grad-CAM helpers
reports/             Evaluation output (created by training)
dataset/             Local Kaggle dataset (not committed)
requirements.txt
run.py
```

## Requirements and setup

Use Python **3.10–3.12**. TensorFlow wheels may not be available for newer Python versions. On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.12 -m venv .venv`, then `.venv\Scripts\Activate.ps1` before installing requirements.

Start the interface:

```bash
python run.py
```

The app opens at `http://localhost:8501`. The trained checkpoint in `models/brain_tumour_efficientnet.keras` and evaluation artifacts in `reports/` are loaded locally. On MRI Analysis, upload an image, select **Analyze MRI**, and use **Download analysis report (PDF)** to save the result. Model Performance shows the recorded test metrics and confusion matrix.

Without a trained checkpoint, upload validation and the rest of the interface still work, but predictions are disabled. The app never substitutes fabricated scores.

## Dataset download and credentials

The training data is the [Masoud Nickparvar Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Kaggle access requires a free Kaggle account and API credentials. Minimum setup:

1. In Kaggle account settings, create an API token and download `kaggle.json`.
2. Place it at `~/.kaggle/kaggle.json` and restrict access (`chmod 600 ~/.kaggle/kaggle.json` on macOS/Linux). Alternatively set `KAGGLE_API_TOKEN` as supported by the installed Kaggle CLI.
3. Activate the virtual environment and run:

```bash
python -m training.prepare_dataset --download
```

The script downloads and inspects the dataset directly under `dataset/`, reporting class counts, exact duplicate groups, and unreadable images. The expected paths are `dataset/Training/{glioma,meningioma,pituitary,notumor}/` and `dataset/Testing/{glioma,meningioma,pituitary,notumor}/`. If credentials are unavailable, download the archive manually and extract those two folders directly into `dataset/`.

## Train and evaluate

```bash
python -m training.train
```

Training uses a fixed seed (42), a stratified 80/20 split of the official `Training` folder, and keeps the official `Testing` folder out of fitting and validation. Exact byte copies are collapsed to one image per split, and exact duplicates crossing Training and Testing stop the run. Augmentation is applied only to training batches. EfficientNetB0 starts from ImageNet weights, trains a classification head, then fine-tunes the last backbone layers. The best validation-loss checkpoint is saved as `models/brain_tumour_efficientnet.keras`; final reports use the official Testing set and are written to `reports/`.

Options:

```bash
python -m training.train --epochs 12 --batch-size 32 --seed 42
python -m training.train --weights none  # offline initialization; usually lower starting quality
python -m training.prepare_dataset       # inspect an existing local dataset
```

The default ImageNet weights require a one-time download through TensorFlow when not cached. Training does not run automatically during app startup. A real checkpoint must exist before the app will classify images.

## Reports and interpretation

Training generates `reports/classification_report.txt`, `classification_report.json`, `confusion_matrix.png`, `training_accuracy.png`, `test_predictions.csv`, and dataset audit summaries. `reports/gradcam_test_examples.png` shows sample held-out images and explanations. In this workspace run, the audit found 1,400 images per class in Training and 400 per class in Testing, no unreadable images, and 153 exact-duplicate groups (187 extra copies) with no duplicates crossing the official split. After deduplication, held-out Testing accuracy was 83.1% on 1,584 unique images. Class recall was 62.4% for Glioma, 70.4% for Meningioma, 99.5% for Pituitary, and 99.3% for No Tumour. These scores describe this model and data split; they are not clinically calibrated probabilities. Basic upload screening and a confidence threshold cannot reliably detect all out-of-distribution images. Do not use output to guide medication, dosage, or treatment. Consult a radiologist or other qualified medical professional.

## Reproducibility and limitations

The default seed and group-aware split are reproducible on a given software/hardware stack, though TensorFlow operations and hardware can still affect exact results. Hash checks detect byte-identical duplicates; they do not detect re-encoded or near-duplicate scans. Dataset folder labels are used as targets. Class imbalance and demographic/acquisition bias may affect performance. No automatic prescription or dosage is provided.
