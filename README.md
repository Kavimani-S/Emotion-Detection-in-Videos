# Emotion Detection in Videos

Detects faces in video frames and classifies each face into one of seven emotions — Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral — drawing the label on the frame and writing an annotated output video.

```mermaid
flowchart LR
    V[Input video] --> F[Frame sampling]
    F --> H[Haar cascade face detection<br/>OpenCV]
    H --> C[Crop + resize 48x48 grayscale<br/>normalise /255]
    C --> M[mini-XCEPTION classifier<br/>pre-trained on FER2013]
    M --> O[Label overlay -> annotated video]
```

## How it works

1. OpenCV Haar cascade (`cascade.xml`) finds faces per frame (`detectMultiScale`, scaleFactor 1.1, minNeighbors 5, minSize 30x30).
2. Each face crop is converted to grayscale, resized to 48x48 (FER2013 input size) and normalised to [0, 1].
3. A pre-trained mini-XCEPTION model (`fer2013_mini_XCEPTION.119-0.65.hdf5`) predicts the emotion; the top label is drawn above the bounding box.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python emotion_detection.py path/to/video.mp4 \
    --model fer2013_mini_XCEPTION.119-0.65.hdf5 \
    --cascade cascade.xml \
    --output output_video.mp4
```

Optional: `--frames-dir output_frames` also saves annotated frames; `--display` shows a live window (press `q` to stop).

> Note: depending on your environment, standalone `keras` may need a backend (e.g. TensorFlow) installed to load the `.hdf5` model. `untitled24.py` is the original Google Colab export, kept for reference; it uses hardcoded `/content/...` paths and does not run outside Colab — use `emotion_detection.py`.

## Model provenance & attribution (honest note)

- The classifier weights are **pre-trained, not trained in this repo**. The filename indicates a mini-XCEPTION trained on FER2013, checkpoint epoch 119, ~0.65 validation accuracy. FER2013 itself is a public facial-expression dataset; ~65% is a realistic figure for it given label noise.
- The original source and licence of the committed `.hdf5` weights and `cascade.xml` are **not documented in this repository**, so redistribution/commercial rights are unclear. Verify the source and licence before reusing these binaries beyond personal/educational experimentation; if in doubt, download the Haar cascade from OpenCV and train or fetch FER2013 weights from a clearly-licensed source.
- My contribution here is the video pipeline (detection → preprocessing → inference → annotated output) and its cleanup into a CLI, not the underlying model.

## Limitations

- Haar cascades miss profile/occluded/small faces and can false-positive on textured backgrounds.
- FER2013 domain shift: webcam lighting, pose and demographics differ from the training data; emotion labels are noisy and culturally loaded — treat output as a demo, not measurement.
- Per-frame inference with no face tracking; labels can flicker between frames.
