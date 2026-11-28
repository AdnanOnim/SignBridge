# SignBridge

Turns sign language into text and speech using your webcam, so Deaf and hard-of-hearing signers can talk with people who don't know sign language.

```
webcam ──► MediaPipe hand tracking ──► 21 points per hand ──► classifier ──► words ──► text + speech
```

Everything runs on your own computer. No video is uploaded anywhere.

## Setup

Python 3.10–3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads MediaPipe's hand model (~7 MB) into `models/`.

## How to use it

### 1. Teach it signs
Record each sign you want it to recognise. Use the sign's meaning as the name:

```powershell
python collect.py hello
python collect.py "thank you"
python collect.py yes
python collect.py no
python collect.py A
```

In the window: make the sign, press **SPACE** to start recording, and move your hand slightly (nearer, further, small tilts). At 200 samples it pauses rather than closing, so press SPACE again to record more, or **Q** to finish. Use `--samples 0` for no limit.

Tips:
- Record each sign in a few short sessions, with different lighting or clothes if you can.
- Record a sign called `_none` with relaxed hands or random movements, so it doesn't guess a word every time it sees a hand. (Names starting with `_` are never typed out.)
- More signers → works for more people. Ask friends to record too.

### 2. Train
```powershell
python train.py
```
This shows the accuracy on samples held back from training and saves `models/sign_classifier.pkl`.
`python train.py --list` shows how many samples you have, and `python train.py --remove hello` deletes a sign so you can re-record it.

### 3. Translate live
```powershell
python translate.py
```
Hold a sign for about half a second and it's added to the message. The session runs until you press Q. If the camera drops out it reconnects by itself.

| Key | Action |
|---|---|
| ENTER | **send**: speak it, save it to the log, copy it, start a new message |
| SPACE | add a space |
| BACKSPACE | delete last character |
| C | clear the current message |
| S | speak the current message |
| K | copy the current message to the clipboard |
| T | **type mode** on/off (see below) |
| P | keep the camera window on top of other windows |
| Q / ESC | quit |

Options: `--confidence 0.8` (stricter), `--hold 10` (faster), `--speak-words` (say each word as it appears), `--type-mode` (start with type mode on), `--camera 1` (other webcam).

### Long conversations
- Press **ENTER** after each message. It's spoken aloud for the hearing person and appears in the history on screen.
- Every message is saved with the time in `conversations/YYYY-MM-DD.txt`, so you can reread or share the conversation later. Anything unsent when you quit is saved too.
- Turn on `--speak-words` if you want each word spoken immediately.

### Social media (WhatsApp, Messenger, Instagram, X, email…)
**Option A: type mode (hands-free)**
1. Press **P** so the camera window stays on top, and drag it to one side of the screen.
2. Press **T** to turn type mode on.
3. Click the message box in WhatsApp Web, Messenger or any other app.
4. Sign. Each word is typed straight into that box. Click back on the camera window and press ENTER to send a line break.

**Option B: copy and paste**
Sign your message, press **K** (or ENTER), then click the chat box and press **Ctrl+V**.

For video calls (Zoom, Meet, WhatsApp video), keep the SignBridge window visible and share it. The other person can read your words, or hear them if you share computer audio.

One-character signs (`A`, `B`, `1`) are spelled into the current word, so you can fingerspell names. Longer names (`hello`) are added as whole words.

## Files

| File | What it does |
|---|---|
| `hands.py` | Hand tracking and turning hands into numbers (shared) |
| `collect.py` | Records examples of a sign into `data/samples.csv` |
| `train.py` | Trains a Random Forest classifier on those examples |
| `translate.py` | Live camera → text → speech |

## Limitations (be honest with users)

- **Handshapes only.** It recognises the shape of your hands at one moment. Signs that are defined by **movement** (e.g. ASL *J*, *Z*, *thank you*, *please*) are only recognised if the handshape alone differs from your other signs.
- It doesn't read facial expressions or body posture, which carry grammar in real sign languages.
- It outputs a sequence of words (*gloss*), not full grammatical English or Bangla sentences.
- It only knows the signs *you* teach it, and works best for the people who recorded them.

## Roadmap — how to make it a real translator

1. **Movement signs:** record short clips (30 frames) instead of single frames and train a sequence model (LSTM/GRU or a small Transformer) on the landmark sequences. `hands.extract_features` already gives you the per-frame input.
2. **Bigger vocabulary from public datasets:** WLASL (ASL, 2000 words), MS-ASL, How2Sign, or BdSLW60 for Bangla Sign Language.
3. **Face and body:** use MediaPipe Holistic / Pose + Face landmarks as extra features.
4. **Gloss → natural sentence:** send the recognised words to a language model to rewrite `ME GO STORE TOMORROW` as "I'm going to the store tomorrow."
5. **Two-way chat:** add speech-to-text so the hearing person's reply shows up as text for the signer.
6. **Ship it:** a phone app (MediaPipe runs on Android/iOS) or a web version.
7. **Work with the Deaf community** to choose the vocabulary and test it. That matters more than any model choice.
