"""Emotion detection in video frames.

Pipeline: Haar-cascade face detection (OpenCV) -> 48x48 grayscale crop ->
pre-trained FER2013 mini-XCEPTION classifier -> emotion label overlay.

Refactored from the original Colab notebook export (untitled24.py, kept for
reference) into a runnable CLI with explicit paths. The model weights
(fer2013_mini_XCEPTION.119-0.65.hdf5) are pre-trained; see README for
provenance/licence notes.
"""

import argparse
import os

import cv2
import keras
import numpy as np

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument("--model", default="fer2013_mini_XCEPTION.119-0.65.hdf5",
                        help="Path to the pre-trained Keras model (.hdf5)")
    parser.add_argument("--cascade", default="cascade.xml",
                        help="Path to the Haar cascade XML")
    parser.add_argument("--output", default="output_video.mp4",
                        help="Path for the annotated output video")
    parser.add_argument("--frames-dir", default=None,
                        help="Optional directory to also save annotated frames as JPGs")
    parser.add_argument("--display", action="store_true",
                        help="Show frames in a window while processing (press q to stop)")
    return parser.parse_args()


def main():
    args = parse_args()
    face_cascade = cv2.CascadeClassifier(args.cascade)
    if face_cascade.empty():
        raise SystemExit(f"Could not load Haar cascade: {args.cascade}")
    model = keras.models.load_model(args.model)

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 20
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)

    frame_counter = 0
    while True:
        ret, frame = capture.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for x, y, w, h in faces:
            face_roi = gray[y:y + h, x:x + w]
            face_roi = cv2.resize(face_roi, (48, 48))
            face_roi = face_roi.astype("float") / 255.0
            face_roi = np.expand_dims(face_roi, axis=0)
            face_roi = np.expand_dims(face_roi, axis=-1)

            prediction = model.predict(face_roi, verbose=0)[0]
            label = EMOTION_LABELS[int(np.argmax(prediction))]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        writer.write(frame)
        if args.frames_dir:
            cv2.imwrite(os.path.join(args.frames_dir, f"frame_{frame_counter}.jpg"), frame)
        frame_counter += 1

        if args.display:
            cv2.imshow("Emotion detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Processed {frame_counter} frames. Output video saved as {args.output}")


if __name__ == "__main__":
    main()
