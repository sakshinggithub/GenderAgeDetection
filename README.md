# Gender and Age Detection (Streamlit)

Compact repo for realtime age and gender estimation using a Keras model and OpenCV face detection.

Contents
- `app.py` — Streamlit UI (upload image, webcam, history)
- `train_transfer_learning.py` — training script (MobileNetV2 / VGG16)
- `gender_age_model.h5` — example model file (not always present)
- `dataset/` — expected dataset folder (UTKFace-style or CSV labels)
- `requirements.txt`, `run_app.ps1`, `run_app.bat`

Quick start (Windows PowerShell)

1) Create & activate a virtual environment (recommended):

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Run the Streamlit app:

```powershell
streamlit run app.py
```

Notes
- The UI expects a trained model file named `gender_age_model.h5` in the project root. If missing, the app shows instructions to train or use the included run scripts.
- Alternatively use the provided launcher scripts which reference a `.venv312` virtual environment:
	- PowerShell: `.
un_app.ps1`
	- Batch: `.
un_app.bat`

Training the model

Prepare `dataset/` using one of two formats:
- UTKFace-style filenames: `<age>_<gender>_<race>_*.jpg` (gender: 0=Male, 1=Female)
- CSV labels: `dataset/images/` + `dataset/labels.csv` with columns `image,age,gender`

Example training command (MobileNetV2):

```powershell
python train_transfer_learning.py --data_dir dataset --base mobilenetv2 --initial_epochs 10 --fine_tune_epochs 8 --out gender_age_model.h5
```

Or with VGG16 backbone:

```powershell
python train_transfer_learning.py --data_dir dataset --base vgg16 --initial_epochs 10 --fine_tune_epochs 8 --out gender_age_model.h5
```

Preparing the repository for GitHub

- Make sure you do NOT commit large virtual environments or datasets. If you accidentally added them, remove them from the repo and add them to `.gitignore`.
- To push to GitHub:

```powershell
git remote add origin https://github.com/USERNAME/REPO.git
git branch -M main
git push -u origin main
```

Included sample dataset
-----------------------

This repository includes a tiny sample of face images in `dataset_sample/` so you can run the app locally without downloading the full dataset. The full UTKFace-style dataset is large — download it from a trusted mirror and extract the images into `dataset/`.

Recommended download sources:

- GitHub mirror (static host): https://susanqq.github.io/UTKFace/
- Kaggle mirror (requires login): https://www.kaggle.com/datasets/jangedoo/utkface-new

After downloading, extract images into `dataset/` and run the training or app as described above. Do NOT commit the full `dataset/` to this repository; use GitHub LFS or external storage if you need to share the dataset.

Quick check after placing images:

```powershell
ls dataset | Select-Object -First 10
```

Troubleshooting
- If TensorFlow is not installed, the app shows a helpful message and suggests using `run_app.bat` or `run_app.ps1` that point to a pre-created `.venv312` environment.
- If the app cannot find faces in images, try better lighting or frontal faces.

License
- Add a license if you plan to publish this project publicly.

If you want, I can: create a GitHub repo for you (needs `gh`), or add a `LICENSE` file and remove the committed virtual environment. Tell me which. 
