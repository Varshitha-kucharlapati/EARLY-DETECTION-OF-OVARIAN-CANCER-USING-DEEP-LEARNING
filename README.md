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

## Usage and limitations

No code or assets from the original uploaded repository were reused. Review the implementation and describe actual contributions accurately when presenting the project. Dependencies and external datasets retain their own license terms. Educational use only, not for medical decisions. Do not upload identifiable patient information. Local development server only.

## Compact real dataset workflow (V4)

Source: [UBC-OCEAN Thumbnails](https://huggingface.co/datasets/NouRed/UBC-OCEAN-Thumbnails), derived from [UBC-OCEAN](https://www.kaggle.com/competitions/UBC-OCEAN), Bashashati et al., 2023. The dataset page lists 513 labeled 300×300 images and a 40.3 MB Parquet file. Review the original competition rules, dataset access conditions and any derivative terms before using it; availability does not imply permission to redistribute. Do not commit source images or trained weights to GitHub without appropriate permission.

After installing the updated `requirements.txt` and confirming permitted use, run from the project folder:

```powershell
python setup_real.py --confirm-terms
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The setup command downloads and extracts the dataset automatically, removes pixel-identical duplicates, prepares stratified image-level splits and trains a new CNN. The thumbnail data has no documented patient identifier column; consequently patient-level leakage cannot be ruled out. Metrics are exploratory, not estimates of clinical performance. For patient-independent research use the separate manifest-based workflow above. Output metrics include accuracy, macro precision, macro recall, macro F1 and a confusion matrix. The web app uses the exploratory model only when its checkpoint and metadata are present, and labels its limitations. The geometric demo remains isolated. No real images or medically trained weights are bundled; network access prevented an end-to-end download and real-data training in the packaging environment.
