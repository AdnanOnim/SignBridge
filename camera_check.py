"""Live camera check: shows hand tracking only. Records nothing.

Usage:
    python camera_check.py          (Q or ESC to quit)

What you should see: coloured skeleton lines on your hands
(orange = left, green = right), and a frame rate of 15+ FPS.
"""
import time

import cv2

from hands import HandTracker, draw_hands, open_camera, put_text


def main():
    tracker = HandTracker()
    cap = open_camera(0)
    last, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped giving pictures.")
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.detect(frame)
        draw_hands(frame, hands)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - last, 1e-6))
        last = now
        names = ", ".join(side for side, _ in hands) or "none"
        put_text(frame, f"Hands: {len(hands)} ({names})", (20, 40), 1.0,
                 (80, 220, 120) if hands else (0, 200, 255))
        put_text(frame, f"FPS: {fps:.0f}", (20, 80), 0.8)
        put_text(frame, "Q to quit", (20, frame.shape[0] - 20), 0.6, (200, 200, 200), 1)
        cv2.imshow("SignBridge - camera check", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
