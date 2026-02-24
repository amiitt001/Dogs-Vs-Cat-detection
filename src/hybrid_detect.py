"""Hybrid detection: YOLOv8 object detection + CNN cat/dog classification."""

import argparse
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from src.config import IMG_SIZE, MODEL_SAVE_PATH, YOLO_MODEL, YOLO_CONF


def run_hybrid_detection(video_path, output_path="hybrid_output.mp4"):
    """Run hybrid YOLO + CNN detection on a video.

    Args:
        video_path: Path to input video.
        output_path: Path to save annotated output video.
    """
    yolo_model = YOLO(YOLO_MODEL)
    cnn_model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    print(f"Processing video: {video_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = yolo_model(frame, conf=YOLO_CONF, verbose=False)

        for box in results[0].boxes:
            cls = int(box.cls[0])
            label = yolo_model.names[cls]

            if label in ("cat", "dog"):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                crop_resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
                crop_norm = crop_resized / 255.0
                crop_input = np.expand_dims(crop_norm, axis=0)

                prediction = cnn_model.predict(crop_input, verbose=0)[0][0]

                if prediction > 0.5:
                    final_label, confidence = "DOG", prediction
                else:
                    final_label, confidence = "CAT", 1 - prediction

                color = (0, 255, 0) if final_label == "CAT" else (255, 165, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{final_label} ({confidence:.2f})",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )

        out.write(frame)

        if frame_count % 50 == 0:
            print(f"  Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Done — {frame_count} frames processed. Output saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Hybrid YOLO + CNN cat/dog video detection.")
    parser.add_argument("video", help="Path to input video file.")
    parser.add_argument("-o", "--output", default="hybrid_output.mp4", help="Output video path.")
    parser.add_argument("--yolo-model", default=YOLO_MODEL, help="YOLO model name/path.")
    parser.add_argument("--cnn-model", default=MODEL_SAVE_PATH, help="CNN .h5 model path.")
    args = parser.parse_args()

    run_hybrid_detection(args.video, args.output)


if __name__ == "__main__":
    main()
