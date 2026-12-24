# 📦 Smart Shelf Analyzer - Retail Shelf Monitoring with YOLOv8-OBB & YOLOv11

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-latest-FF4B4B.svg)](https://streamlit.io/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%20%26%20YOLOv11-7A1FA2.svg)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-latest-5C3EE8.svg)](https://opencv.org/)
[![Docker](https://img.shields.io/badge/Docker-latest-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Smart Shelf Analyzer** is a Streamlit-based retail shelf monitoring tool that uses **YOLOv8n-OBB** for shelf detection and **YOLOv11** for product detection. Given an uploaded shelf image, it detects shelves and products, counts the products on each shelf, estimates shelf capacity from median product width, and flags the number of missing (empty) product spots with spatial analysis.

---

## ✨ Key Features

### 🎯 1. Shelf Detection with YOLOv8n-OBB
- Detects shelves as oriented bounding boxes (OBB) and extracts their polygons.
- Overlays labelled shelf outlines on the annotated output image.

### ⚡ 2. Product Detection with YOLOv11
- Detects individual products as axis-aligned bounding boxes across the image.

### 🔍 3. Spatial Shelf Analysis
- Assigns each detected product to a shelf using `cv2.pointPolygonTest` on the product's center.
- Estimates how many products fit on each shelf from the median product width, then draws red rectangles for empty slots and computes the missing count.

### 📊 4. Streamlit Interface
- Upload a JPG/PNG shelf image and get a side-by-side view of the annotated image and a text summary (`🟩 Detected` / `⬜ Empty` per shelf).

### 🐳 5. Dockerized Deployment
- Includes a base Dockerfile and an application Dockerfile for containerized training and serving.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Uploaded Shelf Image] --> B[YOLOv8n-OBB Shelf Detection]
    A --> C[YOLOv11 Product Detection]
    B --> D[Shelf Polygons OBB]
    C --> E[Product Bounding Boxes]
    D --> F[Spatial Shelf Analysis]
    E --> F
    F --> G[Annotated Image with Boxes & Labels]
    F --> H[Per-Shelf Summary - Detected vs Empty]
    G --> I[Streamlit UI Display]
    H --> I
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Language**: Python 3.10+
- **Deep Learning**: Ultralytics (YOLOv8-OBB and YOLOv11)

### Data & Processing
- **Computer Vision**: OpenCV (drawing, polygon tests)
- **Numerics**: NumPy

### Frontend / Interface
- **UI Framework**: Streamlit
- **Deployment**: Docker (base + app Dockerfiles)

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10+**
- Trained models exported to:
  - `shelves/train*/weights/best.pt` (shelf detection, e.g. `shelves/train3/weights/best.pt`)
  - `products/train*/weights/best.pt` (product detection, e.g. `products/train8/weights/best.pt`)
- **Roboflow API key** in an environment variable named `ROBOFLOW_API_KEY` (only for downloading the training data)

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Shelves_monitoring.git
cd Shelves_monitoring
```

### 2. Install Dependencies
```bash
pip install ultralytics opencv-python streamlit numpy
```

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

### 4. Use the App
Upload a shelf image (JPG, JPEG, or PNG) and review the per-shelf product count and empty-spot estimates.

---

## 📏 Results

Scores on the validation images, both models trained at 320 px:

| Model | Validation images | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Products (YOLO11m, 32 epochs) | 2,000 | 0.882 | 0.548 | 0.882 | 0.816 |
| Shelves (YOLOv8n-OBB, 16 epochs) | 370 | 0.944 | 0.775 | 0.883 | 0.914 |

These measure detection only. The missing-product count per shelf has not been measured yet.

---

## 🧪 Testing & Verification

No automated test suite is included. Verify the pipeline by uploading a shelf image and confirming the annotated output shows shelf labels, green product boxes, red empty slots, and a correct `🟩 Detected` / `⬜ Empty` summary per shelf.

---

## 📁 Project Structure

```text
Shelves_monitoring/
├── app.py                  # Main Streamlit application
├── shelf_detection.py      # YOLOv8n-OBB shelf polygon detection
├── product_detection.py    # YOLOv11 product box detection
├── shelf_analysis.py       # Spatial analysis - capacity & missing slots
├── base.Dockerfile         # Base image for training/dependencies
├── app.Dockerfile          # Container image for the Streamlit app
├── notebooks/              # Training & data notebooks
│   ├── downloading_data.ipynb
│   ├── training_shelves.ipynb
│   └── training_products.ipynb
├── .gitignore
├── .dockerignore
└── README.md               # Project documentation
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
