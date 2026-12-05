# 🔥 FireWatch
**A Lightweight Deep Learning Framework for Real-Time Fire and Smoke Detection in General Environments**

YOLOv8n + OpenCV + Streamlit. Runs fully on **CPU** (no NVIDIA GPU needed).

## What is in this folder
```
FireWatch/
├── app.py            Streamlit dashboard (image / video / webcam / evaluation)
├── train.py          Fine-tunes YOLOv8n on the Roboflow dataset -> best.pt
├── evaluate.py       Computes REAL precision, recall, F1, mAP@0.5, confusion matrix, speed
├── best.pt           YOUR trained model (created by train.py - not included yet)
├── requirements.txt
├── dataset/          Extract the Roboflow YOLOv8 download here
├── models/           Optional spare model files
├── utils/            detector.py, history.py, dataset.py
└── outputs/          Processed images, metrics.json, confusion matrix
```

> **Important:** `best.pt` is not in the zip. A fire detector must be trained on the
> fire/smoke dataset first (Step 3). Nothing in this project shows made-up results:
> the Evaluation page stays empty until you run `evaluate.py`.

---
## Step 0 - Requirements
* Python **3.10 or 3.11** (check: `python --version`). Python 3.12+ may have PyTorch issues.
* VS Code with the Python extension.

## Step 1 - Open the project and install libraries
Open the `FireWatch` folder in VS Code (File > Open Folder), then open a terminal (Ctrl+`).

**Windows**
```
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
**macOS / Linux**
```
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
The first `pip install torch ...` line installs the CPU-only PyTorch (no CUDA).

## Step 2 - Download and check the dataset
1. Open the Roboflow dataset link from your assignment sheet ("Fire and Smoke Detection", 6,391 images).
2. Choose a version > **Download Dataset** > format **YOLOv8** > download the zip.
3. Extract it **into the `dataset/` folder** so you see `dataset/data.yaml`, `dataset/train/`, `dataset/valid/`, `dataset/test/`.
4. Verify classes and labels:
```
python utils/dataset.py dataset
```
It prints the class names, images per split and boxes per class.
* If you see two classes (fire and smoke) the app detects them separately.
* If there is only **one** class, fire and smoke are combined - write this as a limitation in your report.

## Step 3 - Get a trained model (best.pt)
**Option A - Google Colab (recommended, ~15-30 min, free GPU).** Training on a laptop CPU can take hours.
1. Go to colab.research.google.com > New notebook > Runtime > Change runtime type > **T4 GPU**.
2. Upload the `FireWatch` folder (with the dataset inside) to Colab, or upload the dataset zip and unzip it into `FireWatch/dataset`.
3. Run:
```
!pip install ultralytics
%cd FireWatch
!python train.py --epochs 50 --imgsz 640 --batch 16 --device 0
```
4. Download `best.pt` and put it in your local `FireWatch/` folder (next to `app.py`).

**Option B - train on your laptop CPU (slow).** Use a smaller image size, fewer epochs, and optionally a fraction of the data:
```
python train.py --epochs 15 --imgsz 416 --batch 8 --fraction 0.3
```
`train.py` copies the best weights to `best.pt` automatically.

> `yolov8n.pt` (downloaded automatically) is only the *starting* weights - not a fire detector.

## Step 4 - Evaluate (real numbers for your report)
```
python evaluate.py
```
Prints and saves precision, recall, F1-score, mAP@0.5, mAP@0.5:0.95, per-class results and inference time to `outputs/metrics.json`, plus `outputs/confusion_matrix.png`. Metrics use the test split (or validation split if there is no test split). Use these exact numbers in your report and slides.

## Step 5 - Run the dashboard
```
streamlit run app.py
```
The browser opens at http://localhost:8501.
* **Image:** upload, see boxes + confidence, banner, download processed image.
* **Video:** upload, press *Start detection*. Raise "Process every Nth frame" if it is slow.
* **Webcam:** snapshot, or live stream (tick the box; untick to stop).
* **Model evaluation:** shows the metrics from Step 4.
* **Incident history:** table at the bottom, downloadable as CSV.
* Banners: green = normal, orange = smoke, red = fire.

Take screenshots of each page for your report and presentation.

---
## Troubleshooting
| Problem | Fix |
|---|---|
| `Model file not found: best.pt` | Finish Step 3 and put `best.pt` next to `app.py`. |
| `ModuleNotFoundError: ultralytics` | Activate the venv, then `pip install -r requirements.txt`. |
| `streamlit` not recognised | Use `python -m streamlit run app.py`. |
| `data.yaml not found` | Extract the dataset so `dataset/data.yaml` exists (not `dataset/dataset/data.yaml`). |
| Dataset path errors in training | `train.py` rewrites paths into `dataset/data_fixed.yaml` automatically. |
| Training very slow | Use Colab (Step 3A) or lower `--imgsz`, `--epochs`, add `--fraction 0.3`. |
| Out-of-memory / laptop freezes | Use `--batch 4` and `--imgsz 320`. |
| Webcam will not open | Close Zoom/Teams/Camera app; allow camera permission; use the Snapshot tab instead. |
| Video is slow | Increase "Process every Nth frame" or lower inference size in the sidebar. |
| Nothing detected | Lower the confidence slider (e.g. 0.15); check your training results. |
| Port already in use | `streamlit run app.py --server.port 8502`. |

## Honest limitations (use in your report)
* Accuracy depends entirely on the quality of the single Roboflow dataset and how long you train.
* Small/distant flames, sunsets, red lights and fog can cause false alarms or misses.
* CPU inference is real-time only at small image sizes; video uses frame skipping.
* Webcam live mode processes the default camera (index 0) only.
