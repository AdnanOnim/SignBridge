"""Automatic check that SignBridge works - no camera or recorded signs needed.

Usage:
    python test_signbridge.py

Checks, in order:
  1. all libraries import
  2. the hand tracking model loads and runs
  3. hands are turned into the right-sized feature vector
  4. training works (on fake data, in a temp folder - your data is untouched)
  5. the sentence builder adds words/letters correctly
  6. your camera can be opened (skipped with --no-camera)
"""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

results = []


def check(name):
    def wrap(fn):
        try:
            detail = fn()
            results.append((True, name, detail or ""))
        except Exception as e:
            results.append((False, name, f"{type(e).__name__}: {e}"))
        return fn
    return wrap


@check("Libraries import")
def _():
    import cv2, mediapipe, pyttsx3, sklearn  # noqa: F401
    return f"mediapipe {mediapipe.__version__}, opencv {cv2.__version__}"


@check("Hand tracking model loads and runs")
def _():
    import hands
    t = hands.HandTracker()
    found = t.detect(np.zeros((480, 640, 3), np.uint8))
    t.close()
    assert found == [], "found hands in a black image?"
    return "ok"


@check("Feature extraction")
def _():
    import hands
    pts = np.random.default_rng(0).random((21, 3)).astype(np.float32)
    one = hands.extract_features([("Right", pts)])
    two = hands.extract_features([("Left", pts), ("Right", pts)])
    assert one.shape == (hands.FEATURE_SIZE,)
    assert one[-2:].tolist() == [0.0, 1.0] and two[-2:].tolist() == [1.0, 1.0]
    assert hands.extract_features([]) is None
    # same hand shape, moved and resized -> same features
    moved = hands.extract_features([("Right", pts * 0.5 + 0.2)])
    assert np.allclose(one, moved, atol=1e-4), "features depend on hand position/size"
    return f"{hands.FEATURE_SIZE} numbers per frame"


@check("Training on fake data")
def _():
    import hands, train
    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp())
    train.DATA_PATH, train.CLASSIFIER_PATH = tmp / "s.csv", tmp / "m.pkl"
    with open(train.DATA_PATH, "w", newline="") as f:
        w = csv.writer(f)
        for k, label in enumerate(["hello", "yes", "A"]):
            base = rng.random(hands.FEATURE_SIZE) + k
            for _ in range(50):
                w.writerow([label, *(base + rng.normal(0, 0.02, hands.FEATURE_SIZE))])
    argv, sys.argv = sys.argv, ["train.py"]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        train.main()
    sys.argv = argv
    assert train.CLASSIFIER_PATH.exists()
    return "model trained and saved"


@check("Sentence builder")
def _():
    from translate import SentenceBuilder
    sb = SentenceBuilder(hold_frames=5, min_conf=0.7)
    stream = ["hello"] * 6 + [None] + ["A"] * 5 + [None] + ["B"] * 5 + ["_none"] * 5 + [None] + ["yes"] * 5
    for label in stream:
        sb.update(label, 0.9 if label else 0.0)
    assert sb.text == "hello AB yes ", repr(sb.text)
    sb2 = SentenceBuilder(hold_frames=5, min_conf=0.7)
    for _ in range(10):
        sb2.update("hello", 0.3)  # low confidence -> ignored
    assert sb2.text == ""
    return repr(sb.text)


if "--no-camera" not in sys.argv:
    @check("Camera opens")
    def _():
        import cv2
        from hands import open_camera
        cap = open_camera(0)
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None, "camera opened but gave no picture"
        return f"{frame.shape[1]}x{frame.shape[0]}"


@check("Your trained model")
def _():
    import pickle
    from hands import CLASSIFIER_PATH
    if not CLASSIFIER_PATH.exists():
        return "none yet (run collect.py, then train.py)"
    with open(CLASSIFIER_PATH, "rb") as f:
        clf = pickle.load(f)
    return "knows: " + ", ".join(clf.classes_)


print()
for ok, name, detail in results:
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<36} {detail}")
failed = sum(not ok for ok, *_ in results)
print(f"\n{len(results) - failed}/{len(results)} checks passed.")
sys.exit(1 if failed else 0)
