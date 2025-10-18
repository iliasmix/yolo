# 🍽️ YOLOv8 Object Detection Project
### Course Project – Computer Vision / Deep Learning

---

## 🎯 Objective
This project demonstrates the implementation and training of a **YOLOv8 (You Only Look Once)** object detection model
for detecting **forks, spoons, and frying pans** in images.

The model is trained using a custom dataset hosted on **Roboflow** and built on top of the **Ultralytics YOLOv8** framework.

---

## ⚙️ Tools & Libraries

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)  
- [Roboflow](https://roboflow.com)  
- `Python 3.10+`  
- `IPython`, `matplotlib`, `os`

---

## 📦 Installation

Run the following commands in **Google Colab** or your environment:

```python
!pip install ultralytics
!pip install roboflow
```

---

## 🧠 Model Setup & Dataset

```python
from ultralytics import YOLO
from roboflow import Roboflow

# Load base YOLOv8 model
model = YOLO('yolov8n.pt')

# Connect to Roboflow workspace and dataset
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("trial-nxr3b").project("my-first-project2-3gem0")
version = project.version(2)
dataset = version.download("yolov8")
```

- **Dataset name:** `my-first-project2-3gem0`  
- **Version:** 2  
- **Framework:** YOLOv8  
- **Objects detected:** forks, spoons, and frying pans

---

## 🚀 Model Training

```python
model.train(
    data=dataset.location + "/data.yaml",
    epochs=30,   # Increase for better accuracy (e.g., 50+)
    imgsz=640,
    batch=8
)
```

**Training Output:**  
- Loss curves  
- Precision/Recall plots  
- mAP (mean Average Precision)  
- Confusion matrix  

---

## 📊 Visualization of Results

```python
from IPython.display import Image as IPImage, display as ipydisplay
import os

HOME = os.getcwd()

# Display training results
ipydisplay(IPImage(filename=f'{HOME}/runs/detect/train5/results.png', width=600))
ipydisplay(IPImage(filename=f'{HOME}/runs/detect/train5/confusion_matrix.png', width=600))
```

These plots visualize:
- Model training performance
- Class-wise accuracy
- False positives vs true positives

---

## 🔍 Model Inference

```python
results = model.predict(
    source='/content/My-First-Project2-2/train/images/pexels-n-voitkevich-6275162_jpg.rf.df0a2b2fa875f757129d71428277fb40.jpg',
    save=True
)

# Display output image with detections
ipydisplay(IPImage(filename=f'{HOME}/runs/detect/predict/pexels-n-voitkevich-6275162_jpg.rf.df0a2b2fa875f757129d71428277fb40.jpg', width=600))
```

**Result:**  
The image displays bounding boxes and labels for detected objects such as forks, spoons, and frying pans.

---

## 📈 Results Summary

| Metric | Description |
|--------|--------------|
| **Precision** | Accuracy of predicted detections |
| **Recall** | Ratio of correctly detected objects |
| **mAP@50** | Mean average precision at 0.5 IoU threshold |
| **mAP@50-95** | Mean average precision over multiple IoU thresholds |

*(Actual values depend on your dataset and training epochs.)*

---

## 🧩 Project Folder Structure

```
📁 runs/
 ├── detect/
 │   ├── train5/
 │   │   ├── results.png
 │   │   ├── confusion_matrix.png
 │   └── predict/
 │       └── <predicted_images>.jpg
```

---

## 🚀 Run on Google Colab

Click below to open this notebook directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iliasmix/AIstuff/blob/main/YOLOv8_Utensils_Detection.ipynb)

---

## 📚 References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com)
- [Roboflow Documentation](https://docs.roboflow.com)

---

© 2025 – Neural Networks & Deep Learning Project
