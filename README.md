# Ovarian Histology Research Lab

Python/FastAPI computer-vision research prototype with a PyTorch convolutional neural network, image preprocessing, reproducible training and held-out evaluation.

## Quick start (Windows)

Python 3.11 is recommended. In PowerShell, open the extracted project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and select **Run sample demonstration**. An uploaded JPEG or PNG can also be processed without a trained clinical research model.

## Bundled demonstration

240 procedurally generated geometric images, 160 training, 40 validation and 40 held-out test. The classes are circles, horizontal lines, vertical lines, diagonal lines and grids. The bundled demo weights and measured metrics (`models/demo.json`) are exclusively for software testing. They do not represent ovarian tissue or diagnostic performance. The demo weights cannot be used on the clinical upload route.

To reproduce training:

```powershell
.\.venv\Scripts\python.exe generate_demo.py
.\.venv\Scripts\python.exe train.py --mode demo --data data/demo --epochs 8
```

## Real histopathology research

No real patient data or medically trained model is bundled. A candidate five-subtype dataset is Sunil Thite, Ovarian Cancer Subtype Classification, https://www.kaggle.com/datasets/sunilthite/ovarian-cancer-classification-dataset. Verify the current license, upstream image rights and patient-level identifiers before use. Alternatively consult the UBC-OCEAN data access terms: https://www.kaggle.com/competitions/UBC-OCEAN/data. Do not redistribute images without permission.

Organize authorized de-identified JPEG/PNG files into `data/research/train/CC/`, `data/research/val/CC/`, `data/research/test/CC/` and equivalent folders for EC, HGSC, LGSC, MC. Separate all images from each patient into one split only. A CSV manifest with columns `path,patient_id` must contain each file path relative to `data/research` and a pseudonymous patient ID. Do not substitute image filenames for patient identifiers unless the data provider confirms a one-to-one mapping. The script checks exact cross-split duplicates and patient overlaps; near-duplicates and source quality still require manual review.

```powershell
.\.venv\Scripts\python.exe train.py --mode research --data data/research --patient-manifest patients.csv --source "Dataset citation and license" --epochs 20
```

Training saves the best validation checkpoint as `models/research.pt`, and records test accuracy, macro recall and confusion matrix in `models/research.json`. Research scores become available on upload only when the research checkpoint and its matching metadata are present. Scores are uncalibrated and do not establish a cancer diagnosis, stage, absence of cancer or clinical validity. This five-class model is not a screening model.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m tests.smoke
```


