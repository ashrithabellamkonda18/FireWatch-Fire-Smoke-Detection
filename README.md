# 🔥 FireWatch – AI-Based Fire and Smoke Detection

An AI-powered fire and smoke detection system built using **YOLOv8, Computer Vision, OpenCV, and Streamlit**. FireWatch analyzes images, videos, and webcam input to identify potential fire and smoke incidents and display detection results through an interactive dashboard.

## 🚀 Project Overview

FireWatch aims to support early identification of fire and smoke using deep learning-based object detection.

The system uses a trained YOLOv8s model to detect two classes:

- 🔥 Fire
- 💨 Smoke

Detected objects are displayed with bounding boxes and confidence scores.

## ✨ Key Features

- **Image Analysis:** Upload an image and detect fire or smoke.
- **Video Analysis:** Analyze video input and visualize detected objects.
- **Webcam Detection:** Perform detection using a connected webcam.
- **Model Evaluation:** View available model evaluation results.
- **Incident History:** Review recorded detection events.
- **Adjustable Detection Settings:** Configure confidence threshold and inference image size.
- **GPU Support:** Uses CUDA when a compatible GPU is available; otherwise, it can use CPU.

## 🧠 Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | YOLOv8 |
| Computer Vision | OpenCV |
| Dashboard | Streamlit |
| Image Processing | Pillow, NumPy |
| Data Handling | Pandas |
| Model Framework | PyTorch |
| Model Utilities | Ultralytics |

## 🏗️ Project Structure

```text
FireWatch-Fire-Smoke-Detection/
│
├── app.py
├── firewatch_cnn_app.py
├── best_yolov8s.pt
├── best.pt
├── best (1).pt
├── yolov8s.pt
├── yolov8n.pt
│
├── utils/
│   ├── __init__.py
│   ├── detector.py
│   ├── dataset.py
│   └── history.py
│
├── train.py
├── train_local.py
├── train_cnn.py
├── evaluate.py
├── evaluate_local.py
├── test_video.py
│
├── requirements.txt
├── data.yaml
├── Data_dfire_yaml.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ashrithabellamkonda18/FireWatch-Fire-Smoke-Detection.git
```

### 2. Open the project folder

```bash
cd FireWatch-Fire-Smoke-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

**Important:** The main dashboard expects `best_yolov8s.pt` in the project root directory. Make sure the model weights are available before launching the application.

## 📊 Model and Evaluation

The main FireWatch dashboard uses the trained YOLOv8s model.

The project also includes scripts for model training and evaluation:

- `train.py` – YOLOv8n training workflow.
- `train_local.py` – Local YOLOv8s training workflow.
- `evaluate.py` – Evaluation workflow for `best.pt`.
- `evaluate_local.py` – Evaluation workflow for `best_yolov8s.pt`.

Evaluation can include:

- Precision
- Recall
- F1-score
- Mean Average Precision (mAP)
- Confusion Matrix
- Inference time

Actual evaluation results should be reported from the corresponding evaluation output.

## 🔍 How It Works

1. The user provides an image, video, or webcam input.
2. The input is processed using OpenCV and the required image-processing utilities.
3. The trained YOLOv8s model performs object detection.
4. Fire and smoke detections are identified with confidence scores.
5. The dashboard displays the annotated output and detection summary.
6. Detection events can be reviewed through incident history.

## ⚠️ Limitations

- Detection performance depends on the quality and diversity of training data.
- Smoke, fog, lighting conditions, and distant flames may affect predictions.
- Model predictions should not replace professional fire safety systems.
- Detection results should be verified before taking action.

## 🔮 Future Enhancements

- Real-time CCTV integration.
- Automated emergency notifications.
- Improved detection under different environmental conditions.
- Cloud-based monitoring and incident reporting.
- Further model optimization for faster inference.

## 👩‍💻 Project Information

**Project:** FireWatch – AI-Based Fire and Smoke Detection  
**Domain:** Artificial Intelligence and Machine Learning  
**Primary Model:** YOLOv8s  
**Application:** Streamlit Dashboard

---

*FireWatch is developed as an academic deep learning project to explore practical applications of computer vision for fire and smoke detection.*
