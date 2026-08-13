# Gender and Age Detection using Deep Learning

This project includes:
- Streamlit app for image and webcam inference
- Transfer learning training script using MobileNetV2 or VGG16
- Automatic dataset parsing for UTKFace-style filenames

## Dataset format supported

### Option A (your shared dataset)
Put images directly inside `dataset/` with names like:

`<age>_<gender>_<race>_*.jpg`

Example:
`25_1_2_20170116174525125.jpg.chip.jpg`

- `age`: integer age
- `gender`: `0` (Male), `1` (Female)

### Option B (CSV labels)
Use:
- `dataset/images/`
- `dataset/labels.csv` with columns: `image`, `age`, `gender`

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the model

### MobileNetV2 (default)

```bash
python train_transfer_learning.py --data_dir dataset --base mobilenetv2 --initial_epochs 10 --fine_tune_epochs 8 --out gender_age_model.h5
```

### VGG16

```bash
python train_transfer_learning.py --data_dir dataset --base vgg16 --initial_epochs 10 --fine_tune_epochs 8 --out gender_age_model.h5
```

## Run the Streamlit app

```bash
streamlit run app.py
```

The app will load `gender_age_model.h5` automatically.
