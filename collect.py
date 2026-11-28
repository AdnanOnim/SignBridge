"""Record examples of a sign so the app can learn it.

Usage:
    python collect.py hello
    python collect.py "thank you" --samples 300
    python collect.py hello --samples 0        (no limit, record until you quit)

In the camera window:
    SPACE  start / pause recording
    Q/ESC  finish and save
Make the sign, press SPACE, and move your hand a little (closer, further,
slight angles) while it records. More variety = better recognition.
When the target is reached, recording pauses - press SPACE to record more.
"""
import argparse
import csv

import cv2

from hands import (CAMERA_BUSY, DATA_PATH, HandTracker, draw_hands, extract_features,
                   is_black, open_camera, put_text)

WINDOW = "SignBridge - collect"


def main():
    ap = argparse.ArgumentParser(description="Record samples of one sign.")
    ap.add_argument("label", help='What the sign means, e.g. "hello" or "A"')
    ap.add_argument("--samples", type=int, default=200,
                    help="Target number of samples (0 = no limit)")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    label = args.label.strip()
    target = args.samples

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tracker = HandTracker()
    cap = open_camera(args.camera)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    recording, count, failures = False, 0, 0

    with open(DATA_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:            # camera dropped: reconnect
                    cap.release()
                    cap = open_camera(args.camera)
                    failures = 0
                continue
            failures = 0
            frame = cv2.flip(frame, 1)  # mirror, like looking in a mirror
            hands = tracker.detect(frame)
            draw_hands(frame, hands)

            feats = extract_features(hands)
            if recording and feats is not None:
                writer.writerow([label, *(f"{v:.5f}" for v in feats)])
                count += 1
                if target and count % target == 0:
                    recording = False        # pause at each target, don't quit
                    f.flush()

            goal = f"/{target}" if target else ""
            if recording:
                status, color = "RECORDING", (60, 60, 255)
            elif target and count and count % target == 0:
                status, color = "TARGET REACHED - SPACE for more, Q to finish", (80, 220, 120)
            else:
                status, color = "PAUSED - press SPACE", (200, 200, 200)
            put_text(frame, f'Sign: "{label}"   samples: {count}{goal}', (20, 40), 1.0)
            put_text(frame, status, (20, 80), 0.8, color)
            if is_black(frame):
                put_text(frame, CAMERA_BUSY, (20, 120), 0.6, (60, 60, 255))
            elif not hands:
                put_text(frame, "No hand detected", (20, 120), 0.8, (0, 200, 255))
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break                        # window closed with the X button

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f'Saved {count} samples of "{label}" to {DATA_PATH}')
    print("When you've recorded all your signs, run:  python train.py")


if __name__ == "__main__":
    main()
