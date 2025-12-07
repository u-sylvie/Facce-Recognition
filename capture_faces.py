# capture_faces.py
import cv2
import os
import sys

def capture(person_name, num_samples=50):
    folder = f"dataset/{person_name}"
    os.makedirs(folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    count = 0
    print(f"Capturing {num_samples} samples for {person_name}... Look at camera and move slightly.")
    print("Press SPACE to capture, Q to quit")

    while count < num_samples:
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(frame, f"{person_name}: {count}/{num_samples}", (10,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow('Capturing - Press SPACE', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # space
            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                cv2.imwrite(f"{folder}/{person_name}_{count:03d}.jpg", face)
                count += 1
                print(f"   Saved {count}/{num_samples}")
                break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done! Captured {count} images for {person_name}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python capture_faces.py <person_name>")
        exit()
    capture(sys.argv[1].lower())