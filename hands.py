"""Shared hand tracking + feature extraction for SignBridge.

Uses MediaPipe's HandLandmarker to find up to 2 hands (21 points each) and
turns them into a fixed-size feature vector that a classifier can learn from.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DATA_PATH = ROOT / "data" / "samples.csv"
CLASSIFIER_PATH = ROOT / "models" / "sign_classifier.pkl"

# 21 points x (x, y, z) per hand, 2 hand slots, plus 2 "hand present" flags.
FEATURES_PER_HAND = 21 * 3
FEATURE_SIZE = FEATURES_PER_HAND * 2 + 2

# Which landmark pairs to draw as lines (MediaPipe's hand skeleton).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


def ensure_model() -> Path:
    """Download MediaPipe's hand model the first time it's needed (~7 MB)."""
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading hand tracking model (one time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class HandTracker:
    def __init__(self, num_hands: int = 2):
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr):
        """Return a list of (handedness, landmarks[21x3]) for each hand found."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._start) * 1000)
        ts = max(ts, self._last_ts + 1)  # timestamps must strictly increase
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            hands.append((handed[0].category_name, pts))
        return hands

    def close(self):
        self._landmarker.close()


def normalize_hand(pts: np.ndarray) -> np.ndarray:
    """Make a hand's shape independent of where it is and how big it looks.

    - move the wrist to (0, 0, 0)
    - scale so wrist -> middle-finger knuckle has length 1
    """
    centered = pts - pts[0]
    scale = np.linalg.norm(centered[9, :2]) or 1.0
    return (centered / scale).flatten()


def extract_features(hands) -> np.ndarray | None:
    """Turn detected hands into one fixed-length vector (None if no hands)."""
    if not hands:
        return None
    slots = {"Left": np.zeros(FEATURES_PER_HAND, np.float32),
             "Right": np.zeros(FEATURES_PER_HAND, np.float32)}
    present = {"Left": 0.0, "Right": 0.0}
    for side, pts in hands:
        # If MediaPipe labels both hands the same, put the second in the free slot.
        if present.get(side):
            side = "Right" if side == "Left" else "Left"
        slots[side] = normalize_hand(pts)
        present[side] = 1.0
    return np.concatenate([slots["Left"], slots["Right"],
                           [present["Left"], present["Right"]]]).astype(np.float32)


def draw_hands(frame, hands):
    h, w = frame.shape[:2]
    for side, pts in hands:
        color = (255, 170, 60) if side == "Left" else (80, 220, 120)
        xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], color, 2, cv2.LINE_AA)
        for p in xy:
            cv2.circle(frame, p, 4, (255, 255, 255), -1, cv2.LINE_AA)


def open_camera(index: int = 0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Is another app using it?")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


CAMERA_BUSY = "Camera is black: close other apps using it (another SignBridge window, Zoom, Camera app)"


def is_black(frame) -> bool:
    """True when the webcam sends empty frames, usually because another app has it."""
    return float(frame.mean()) < 3.0


def put_text(frame, text, org, scale=0.8, color=(255, 255, 255), thickness=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
