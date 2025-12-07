# train_model.py  ←  FINAL FIXED VERSION
import cv2
import os
import numpy as np
import json
from pathlib import Path

def train():
    data_path = Path("dataset")
    if not data_path.exists():
        print("ERROR: dataset/ folder not found!")
        return

    faces = []
    labels = []
    label_map = {}
    label_id = 0

    print("Scanning dataset folder...")

    for person_name in sorted(os.listdir(data_path)):
        person_path = data_path / person_name
        if not person_path.is_dir():
            continue

        print(f"Found person: {person_name}")
        label_map[label_id] = person_name.title()

        count = 0
        for img_name in os.listdir(person_path):
            img_path = person_path / img_name
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"   Failed to load: {img_path}")
                continue
            if img.size == 0:
                print(f"   Empty image: {img_path}")
                continue

            faces.append(img)
            labels.append(label_id)
            count += 1

        print(f"   → Loaded {count} valid images for {person_name}")
        label_id += 1

    if len(faces) < 2:
        print(f"ERROR: Only {len(faces)} face images found! Need at least 10–20 total.")
        print("Run: python capture_faces.py sylvie   and   python capture_faces.py cynthia   again")
        return

    print(f"Training LBPH model with {len(faces)} images...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    # Save model
    os.makedirs("models", exist_ok=True)
    recognizer.save("models/lbph_model.yml")
    with open("models/label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)

    print("SUCCESS! Model trained and saved")
    print(f"   → models/lbph_model.yml")
    print(f"   → models/label_map.json")
    print(f"   Recognized people: {list(label_map.values())}")

if __name__ == "__main__":
    train()