"""Frame acquisition + cheap image-quality checks.

A camera source is opened only at sampling time, one frame is grabbed, and the
stream is released again. At 1-2 frames/hour this keeps the edge box idle >99%
of the time and avoids holding RTSP sessions open.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def grab_frame(source: str | int, base: Path | None = None) -> np.ndarray:
    """Return a single BGR frame from a file, folder, webcam index or stream URL."""
    src = str(source)
    if src.isdigit():
        return _from_stream(int(src))
    if src.startswith(("rtsp://", "http://", "https://")):
        return _from_stream(src)

    p = Path(src)
    if base is not None and not p.is_absolute():
        p = (base / p).resolve()
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        if not files:
            raise FileNotFoundError(f"No images in folder {p}")
        p = random.choice(files)  # demo mode: simulate a new frame each sample
    img = cv2.imread(str(p))
    if img is None:
        raise FileNotFoundError(f"Cannot read image {p}")
    return img


def _from_stream(src: str | int, warmup: int = 5) -> np.ndarray:
    cap = cv2.VideoCapture(src)
    try:
        if not cap.isOpened():
            raise ConnectionError(f"Cannot open camera stream {src}")
        frame = None
        for _ in range(warmup):  # first frames of RTSP streams are often grey/corrupt
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise ConnectionError(f"No frame received from {src}")
        return frame
    finally:
        cap.release()


VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def sample_video(path: str | Path, n: int = 3) -> list[tuple[float, np.ndarray]]:
    """Evenly spaced frames from a video (start, middle, end ...): the same low-rate
    sampling as a live camera, so a 10-minute clip costs n model runs, not thousands."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        out = []
        if total <= 0:  # some streams/containers don't report a frame count
            ok, f = cap.read()
            return [(0.0, f)] if ok else []
        n = max(1, min(n, total))
        for i in range(n):
            idx = int((i + 0.5) * total / n)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            if ok:
                out.append((round(idx / fps, 1), f))
        return out
    finally:
        cap.release()


def quality(frame: np.ndarray) -> dict[str, float]:
    small = resize_max(frame, 640)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return {
        "brightness": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def resize_max(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


_face = None
_YUNET = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


def _face_boxes(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Haar cascade on OpenCV 4.x; YuNet (models/face_detection_yunet_2023mar.onnx) otherwise."""
    global _face
    if _face is None:
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            _face = ("haar", cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"))
        elif hasattr(cv2, "FaceDetectorYN") and _YUNET.exists():
            _face = ("yunet", cv2.FaceDetectorYN.create(str(_YUNET), "", (320, 320), 0.7))
        else:
            print("[privacy] no face detector available; face blurring disabled. "
                  f"Put the YuNet ONNX model at {_YUNET} to enable it.")
            _face = ("none", None)
    kind, det = _face
    if kind == "haar":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return [tuple(map(int, b)) for b in det.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))]
    if kind == "yunet":
        small = resize_max(frame, 1280)
        s = frame.shape[1] / small.shape[1]
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        return [tuple(int(v * s) for v in f[:4]) for f in (faces if faces is not None else [])]
    return []


def blur_faces(frame: np.ndarray) -> np.ndarray:
    """Privacy: blur faces before anything is stored or sent to an authority."""
    out = frame.copy()
    H, W = out.shape[:2]
    for (x, y, w, h) in _face_boxes(frame):
        x, y = max(0, x), max(0, y)
        roi = out[y:min(H, y + h), x:min(W, x + w)]
        if roi.size:
            out[y:y + roi.shape[0], x:x + roi.shape[1]] = cv2.GaussianBlur(roi, (51, 51), 30)
    return out
