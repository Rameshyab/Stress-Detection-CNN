"""
Inference Script — Real-time and Batch Stress Detection
Supports: single image, folder batch, webcam (live)
"""

import argparse
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

CLASS_NAMES = ['Not Stressed', 'Stressed']
COLORS = [(0, 200, 100), (0, 60, 220)]   # Green, Red (BGR)


def load_model(model_path):
    model = tf.keras.models.load_model(model_path)
    print(f"[INFO] Loaded model from {model_path}")
    return model


def preprocess_face(image_bgr, target_size=(48, 48)):
    """Resize and normalize a BGR face crop."""
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype('float32') / 255.0
    return np.expand_dims(img, axis=0)


def detect_faces(frame):
    """Return list of (x, y, w, h) face bounding boxes."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))


def predict_image(model, image_path, target_size=(48, 48)):
    """Run inference on a single image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    faces = detect_faces(frame)
    if len(faces) == 0:
        print("[WARNING] No face detected in image.")
        return

    for (x, y, w, h) in faces:
        face_crop = frame[y:y+h, x:x+w]
        inp = preprocess_face(face_crop, target_size)
        probs = model.predict(inp, verbose=0)[0]
        pred_idx = np.argmax(probs)
        label = CLASS_NAMES[pred_idx]
        confidence = probs[pred_idx] * 100
        color = COLORS[pred_idx]

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        text = f"{label}: {confidence:.1f}%"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        print(f"[RESULT] {text}")

    out_path = Path(image_path).with_name(
        Path(image_path).stem + "_result.jpg"
    )
    cv2.imwrite(str(out_path), frame)
    print(f"[INFO] Result saved → {out_path}")


def predict_batch(model, folder_path, target_size=(48, 48)):
    """Run inference on all images in a folder."""
    folder = Path(folder_path)
    images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
    print(f"[INFO] Found {len(images)} images in {folder_path}")
    for img_path in images:
        print(f"\n--- {img_path.name} ---")
        predict_image(model, img_path, target_size)


def predict_webcam(model, target_size=(48, 48)):
    """Live webcam stress detection loop."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_faces(frame)
        for (x, y, w, h) in faces:
            face_crop = frame[y:y+h, x:x+w]
            inp = preprocess_face(face_crop, target_size)
            probs = model.predict(inp, verbose=0)[0]
            pred_idx = np.argmax(probs)
            label = CLASS_NAMES[pred_idx]
            confidence = probs[pred_idx] * 100
            color = COLORS[pred_idx]

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{label}: {confidence:.1f}%",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, "Press 'q' to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Stress Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam closed.")


def parse_args():
    parser = argparse.ArgumentParser(description="Stress Detection Inference")
    parser.add_argument("--model",   type=str, required=True,          help="Path to trained .keras model")
    parser.add_argument("--mode",    type=str, default="image",        help="Mode: image | batch | webcam")
    parser.add_argument("--input",   type=str, default=None,           help="Image path or folder (for image/batch modes)")
    parser.add_argument("--size",    type=int, default=48,             help="Input image size (e.g. 48 or 224)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_model(args.model)
    target_size = (args.size, args.size)

    if args.mode == "image":
        if not args.input:
            print("[ERROR] Provide --input path for image mode.")
        else:
            predict_image(model, args.input, target_size)
    elif args.mode == "batch":
        if not args.input:
            print("[ERROR] Provide --input folder for batch mode.")
        else:
            predict_batch(model, args.input, target_size)
    elif args.mode == "webcam":
        predict_webcam(model, target_size)
    else:
        print(f"[ERROR] Unknown mode '{args.mode}'. Choose: image | batch | webcam")
