# Air Omnichord

A webcam-based spatial synthesizer that translates real-time hand gestures into polyphonic chords. Built in Python using MediaPipe, OpenCV, NumPy, and Pygame.

## Overview

Air Omnichord turns your webcam into a contactless instrument. The system tracks your index fingers in real time using MediaPipe hand landmarks and maps them to an interactive dual-dial interface:

* **Left Dial:** Select the root note (**C, D, E, F, G, A, B**). Pointing to the center core mutes the synth.
* **Right Dial:** Select the chord quality (**Major, Minor, Diminished, Augmented, Maj7, Min7**). Pointing to the center resets to Major.

---

## Technical Highlights

* **Multithreaded Audio Engine:** he camera tracking and UI run at 30 FPS on the main thread, while the synth audio runs asynchronously on a background thread. This keeps the audio from cracking or dropping frames when the vision model slows down.
* **Low Latency (~11ms):** Uses small 512-sample buffers at 44.1kHz to keep latency imperceptible while playing.
* **Custom Waveform DSP:** Combines square-wave primary oscillators (35%) and triangle sub-harmonics (25%) through a `tanh` soft-clipping function to generate a warm, analog-style synth sound.
* **Smooth Portamento:** Implements continuous exponential phase accumulation with adjustable glide speeds (`0.08`) for seamless pitch slides between chord changes without audio popping.
* **Jitter Prevention:** Uses a 5-frame hysteresis filter so tiny tracking glitches don't trigger accidental note mutes.

---

## Tech Stack

* **Language:** Python 3.10+
* **Vision & UI:** OpenCV, MediaPipe (`HandLandmarker`), Pygame
* **Audio & Processing:** NumPy, `pygame.mixer`, `threading`

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mukund-22/omnicord.git
cd omnicord
```

### 2. Create and Activate a Virtual Environment

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Required Packages

```bash
pip install opencv-python mediapipe pygame numpy
```

### 4. Run the Application

```bash
python main.py
```

> **Note:** The required MediaPipe model file will be downloaded automatically on the first launch if it is not already present.
