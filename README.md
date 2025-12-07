# LBPH Face Recognition System  
**Real-time Multi-Person Face Recognition using OpenCV LBPH**  
**Embedded Systems Project – 2025**

**Author:** Sylvie  
**Recognized People:** Sylvie • Cynthia  


### Project Features
- Captures face dataset for multiple people
- Trains a robust **LBPH Face Recognizer** (OpenCV)
- Strict confidence threshold → **no false positives** (strangers never misrecognized)
- Clean visual output with colored boxes and names
- Fully meets assignment requirements

---

### Folder Structure
Face-Recognition-LBPH/
├── capture_faces.py         → Capture training images
├── train_model.py           → Train the LBPH model
├── predict.py               → Real-time recognition (demo)
├── dataset/                 → Raw face images (one folder per person)
├── models/
│   ├── lbph_model.yml       → Trained model
│   └── label_map.json       → Maps IDs → names
├── README.md                → This file
└── requirements.txt


---

### How to Run the Project

#### 1. Install Requirements
```bash
pip install opencv-contrib-python numpy

### 2. Capture Faces (Run for each person)
python capture_faces.py sylvie
python capture_faces.py cynthia
Look at camera, press SPACE to capture (~50 images each), press Q to finish.

### 3. Train the Model
python train_model.py
Creates models/lbph_model.yml and label_map.json

### 4. Run Real-Time Recognition
python predict.py