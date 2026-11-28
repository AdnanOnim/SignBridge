"""Live sign language -> text -> speech, built for long conversations.

Usage:
    python translate.py
    python translate.py --type-mode           start with typing into other apps on
    python translate.py --confidence 0.75 --hold 12

Keys (click the camera window first):
    ENTER      send: speak it, save it to the log, copy it, start a new message
    SPACE      add a space
    BACKSPACE  delete last character
    C          clear the current message
    S          speak the current message
    K          copy the current message to the clipboard
    T          type mode on/off: recognised words are typed into the app you
               click on (WhatsApp, Messenger, browser, Word...)
    P          keep this window on top of other windows on/off
    Q / ESC    quit

The session runs until you quit. If the camera drops out it reconnects.
Every sent message is saved in  conversations/YYYY-MM-DD.txt
"""
import argparse
import pickle
import queue
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from hands import (CAMERA_BUSY, CLASSIFIER_PATH, ROOT, HandTracker, draw_hands, extract_features,
                   is_black, open_camera, put_text)

WINDOW = "SignBridge - translate"
LOG_DIR = ROOT / "conversations"


class Speaker:
    """Text-to-speech on a background thread so the video never freezes."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
        except Exception as e:  # no speech engine available
            print(f"Speech disabled: {e}")
            return
        while True:
            text = self.q.get()
            engine.say(text)
            engine.runAndWait()

    def say(self, text):
        if text.strip():
            self.q.put(text)


class Typer:
    """Types text into whichever app currently has keyboard focus."""

    def __init__(self):
        try:
            from pynput.keyboard import Controller
            self._kb = Controller()
        except Exception as e:
            print(f"Type mode unavailable: {e}")
            self._kb = None

    @property
    def available(self):
        return self._kb is not None

    def type(self, text):
        if self._kb and text:
            self._kb.type(text)


def copy_to_clipboard(text):
    try:
        import pyperclip
        pyperclip.copy(text)
        return True
    except Exception as e:
        print(f"Couldn't copy to clipboard: {e}")
        return False


class ConversationLog:
    """Appends every sent message to a dated text file, so nothing is lost."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{datetime.now():%Y-%m-%d}.txt"
        self.history = deque(maxlen=4)       # last few messages shown on screen
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"\n--- session started {datetime.now():%H:%M} ---\n")

    def add(self, text):
        line = f"[{datetime.now():%H:%M}] {text}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self.history.append(line)


class SentenceBuilder:
    """Turns a noisy stream of per-frame guesses into stable words."""

    def __init__(self, hold_frames, min_conf):
        self.hold = hold_frames
        self.min_conf = min_conf
        self.recent = deque(maxlen=hold_frames)
        self.last_committed = None
        self.text = ""

    def update(self, label, conf):
        """Feed one frame's guess. Returns the label if it was just committed."""
        if label is None:              # hands dropped: allow the same sign again
            self.recent.clear()
            self.last_committed = None
            return None
        self.recent.append(label if conf >= self.min_conf else None)
        if len(self.recent) < self.hold:
            return None
        top, n = Counter(self.recent).most_common(1)[0]
        if top is None or n < self.hold * 0.8 or top == self.last_committed:
            return None
        self.last_committed = top
        self.recent.clear()
        if top.startswith("_"):        # e.g. "_none": a "not a sign" class
            return None
        if len(top) == 1:              # a letter: spell it into the current word
            self.text += top
        else:                          # a whole word
            if self.text and not self.text.endswith(" "):
                self.text += " "
            self.text += top + " "
        return top

    def space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""


def wrap(text, width=48, max_lines=3):
    lines, line = [], ""
    for word in text.split(" "):
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    return lines[-max_lines:]


def set_on_top(on):
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on else 0)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confidence", type=float, default=0.7, help="How sure the model must be (0-1)")
    ap.add_argument("--hold", type=int, default=15, help="Frames a sign must be held before it's added")
    ap.add_argument("--speak-words", action="store_true", help="Speak each word as soon as it's recognised")
    ap.add_argument("--type-mode", action="store_true", help="Start with type mode on")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    if not CLASSIFIER_PATH.exists():
        raise SystemExit("No trained model yet. Run collect.py for a few signs, then train.py.")
    with open(CLASSIFIER_PATH, "rb") as f:
        clf = pickle.load(f)
    print("Knows these signs:", ", ".join(c for c in clf.classes_ if not c.startswith("_")))

    tracker = HandTracker()
    cap = open_camera(args.camera)
    speaker = Speaker()
    typer = Typer()
    log = ConversationLog(LOG_DIR)
    sentence = SentenceBuilder(args.hold, args.confidence)
    print(f"Messages are saved to {log.path}")

    type_mode = args.type_mode and typer.available
    on_top = False
    ignore_keys_until = 0.0     # keys our own typing sends to this window are ignored
    notice, notice_until = "", 0.0
    failures = 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)

    def flash(msg):
        nonlocal notice, notice_until
        notice, notice_until = msg, time.time() + 2.5

    while True:
        ok, frame = cap.read()
        if not ok:
            # Camera hiccup: keep the session alive and reconnect.
            failures += 1
            if failures > 30:
                print("Camera lost - reconnecting...")
                cap.release()
                time.sleep(1)
                try:
                    cap = open_camera(args.camera)
                except SystemExit:
                    time.sleep(2)
                failures = 0
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
            continue
        failures = 0

        frame = cv2.flip(frame, 1)
        hands = tracker.detect(frame)
        draw_hands(frame, hands)

        feats = extract_features(hands)
        label, conf = None, 0.0
        if feats is not None:
            probs = clf.predict_proba(feats.reshape(1, -1))[0]
            i = int(np.argmax(probs))
            label, conf = clf.classes_[i], float(probs[i])

        before = sentence.text
        added = sentence.update(label, conf)
        if added:
            if args.speak_words and len(added) > 1:
                speaker.say(added)
            if type_mode and sentence.text.startswith(before):
                typer.type(sentence.text[len(before):])
                ignore_keys_until = time.time() + 0.6

        # --- draw the UI ---
        h, w = frame.shape[:2]
        if label and not label.startswith("_"):
            color = (80, 220, 120) if conf >= args.confidence else (0, 200, 255)
            put_text(frame, f"{label}  {conf:.0%}", (20, 45), 1.2, color, 3)
            cv2.rectangle(frame, (20, 60), (20 + int(200 * conf), 68), color, -1)
        elif is_black(frame):
            put_text(frame, CAMERA_BUSY, (20, 45), 0.6, (60, 60, 255))
        elif not hands:
            put_text(frame, "Show your hands", (20, 45), 1.0, (200, 200, 200))

        badges = []
        if type_mode:
            badges.append(("TYPE MODE ON - click the app to type into", (60, 60, 255)))
        if on_top:
            badges.append(("ON TOP", (255, 200, 80)))
        for n, (text, col) in enumerate(badges):
            put_text(frame, text, (w - 20 - 13 * len(text), 40 + n * 30), 0.6, col)

        # previous messages
        for n, line in enumerate(log.history):
            put_text(frame, line[:70], (20, 110 + n * 28), 0.6, (220, 220, 220), 1)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 150), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        for n, line in enumerate(wrap(sentence.text or "...")):
            put_text(frame, line, (20, h - 115 + n * 36), 1.0)
        put_text(frame, "ENTER send | SPACE | BKSP | C clear | S speak | K copy | T type mode | P on top | Q quit",
                 (20, h - 10), 0.45, (180, 180, 180), 1)
        if time.time() < notice_until:
            put_text(frame, notice, (20, h - 165), 0.8, (80, 220, 120))

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break                                   # closed with the X button
        if key == 255 or time.time() < ignore_keys_until:
            continue

        text = sentence.text.strip()
        if key in (ord("q"), 27):
            break
        elif key == 13:                             # ENTER: send the message
            if text:
                speaker.say(text)
                log.add(text)
                copy_to_clipboard(text)
                if type_mode:
                    typer.type("\n")
                sentence.clear()
                flash("Sent - spoken, saved and copied")
        elif key == ord(" "):
            sentence.space()
            if type_mode:
                typer.type(" ")
                ignore_keys_until = time.time() + 0.6
        elif key == 8:
            sentence.backspace()
        elif key == ord("c"):
            sentence.clear()
        elif key == ord("s"):
            speaker.say(text)
        elif key == ord("k"):
            if text and copy_to_clipboard(text):
                flash("Copied - paste it anywhere with Ctrl+V")
        elif key == ord("t"):
            if typer.available:
                type_mode = not type_mode
                flash("Type mode ON: now click the chat box you want to type into"
                      if type_mode else "Type mode OFF")
            else:
                flash("Type mode unavailable (pip install pynput)")
        elif key == ord("p"):
            on_top = not on_top
            set_on_top(on_top)
            flash("Window stays on top" if on_top else "Window no longer on top")

    # Save anything unsent so a long conversation is never lost.
    if sentence.text.strip():
        log.add(sentence.text.strip() + "  (unsent)")
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"Conversation saved to {log.path}")


if __name__ == "__main__":
    main()
