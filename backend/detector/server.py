"""In-memory YuNet face detector and 384px crop."""

import os
import threading

import cv2
import numpy as np


MODEL = os.environ.get("FACE_MODEL_PATH", "/app/model.onnx")
cv2.setNumThreads(1)
detector = cv2.FaceDetectorYN.create(MODEL, "", (512, 512), score_threshold=0.6)
detector_lock = threading.Lock()


def process_image(data: bytes) -> tuple[str, bytes, int, tuple[float, float] | None]:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return "invalid_image", b"", 0, None
    height, width = image.shape[:2]
    if width < 64 or height < 64:
        return "invalid_image", b"", 0, None
    if max(width, height) > 8192 or width * height > 24_000_000:
        return "image_too_large", b"", 0, None

    scale = min(1.0, 512 / max(width, height))
    small = cv2.resize(image, (round(width * scale), round(height * scale))) if scale < 1 else image
    with detector_lock:
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)
    count = 0 if faces is None else len(faces)
    if count != 1:
        return ("no_face" if count == 0 else "multiple_faces"), b"", count, None

    x, y, face_width, face_height = map(float, faces[0][:4])
    center_x = (x + face_width / 2) / scale
    center_y = (y + face_height / 2) / scale
    side = min(width, height, max(face_width, face_height) / scale * 1.8)
    left = max(0, min(width - side, center_x - side / 2))
    top = max(0, min(height - side, center_y - side / 2))
    x0, y0 = round(left), round(top)
    x1, y1 = min(width, round(left + side)), min(height, round(top + side))
    crop = cv2.resize(image[y0:y1, x0:x1], (384, 384), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return "accepted", encoded.tobytes(), 1, (center_x / width, center_y / height)
