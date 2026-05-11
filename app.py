from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO = {".mp4", ".mov", ".avi", ".mkv"}

app = Flask(__name__)


def detect_simple_objects(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    scores = []
    class_ids = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 1200:
            continue
        boxes.append([x, y, x + w, y + h])
        scores.append(min(1.0, area / (image.shape[0] * image.shape[1])))
        class_ids.append(0)

    if not boxes:
        return image

    detections = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(scores, dtype=np.float32),
        class_id=np.array(class_ids, dtype=np.int32),
    )

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    labels = [f"object {score:.2f}" for score in detections.confidence]
    annotated = box_annotator.annotate(image.copy(), detections=detections)
    annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
    return annotated


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/image", methods=["GET", "POST"])
def image_page():
    if request.method == "GET":
        return render_template("image.html")

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image selected"}), 400

    filename = secure_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE:
        return jsonify({"error": "Unsupported image format"}), 400

    src = UPLOAD_DIR / filename
    file.save(src)

    image = cv2.imread(str(src))
    if image is None:
        return jsonify({"error": "Could not read image"}), 400

    result = detect_simple_objects(image)
    out_name = f"annotated_{filename}"
    out_path = OUTPUT_DIR / out_name
    cv2.imwrite(str(out_path), result)

    return jsonify({"annotated_url": f"/outputs/{out_name}"})


@app.route("/video", methods=["GET", "POST"])
def video_page():
    if request.method == "GET":
        return render_template("video.html")

    file = request.files.get("video")
    if not file:
        return jsonify({"error": "No video selected"}), 400

    filename = secure_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO:
        return jsonify({"error": "Unsupported video format"}), 400

    src = UPLOAD_DIR / filename
    file.save(src)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return jsonify({"error": "Could not read video"}), 400

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_name = f"annotated_{Path(filename).stem}.mp4"
    out_path = OUTPUT_DIR / out_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(detect_simple_objects(frame))

    cap.release()
    writer.release()

    return jsonify({"annotated_url": f"/outputs/{out_name}"})




@app.route("/attention")
def attention_page():
    return render_template("attention.html")

@app.route("/annotation")
def annotation_page():
    return render_template("annotation.html")


@app.route("/save-annotation", methods=["POST"])
def save_annotation():
    payload = request.get_json(force=True)
    name = secure_filename(payload.get("name", "annotation")) or "annotation"
    data = payload.get("data", [])
    path = OUTPUT_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return jsonify({"saved": True, "file": f"/outputs/{path.name}"})


@app.route('/outputs/<path:filename>')
def outputs(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), debug=True)
