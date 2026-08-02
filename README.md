# AirOmnicord

# Air Omnichord

A webcam-based spatial synthesizer that translates real-time hand gestures into polyphonic chords. Built in Python using MediaPipe, OpenCV, NumPy, and Pygame.

## Overview

Air Omnichord turns your webcam into a contactless instrument. The system tracks your index fingers in real time using MediaPipe hand landmarks and maps them to an interactive dual-dial interface:

* **Left Dial:** Select the root note (**C, D, E, F, G, A, B**). Pointing to the center core mutes the synth.
* **Right Dial:** Select the chord quality (**Major, Minor, Diminished, Augmented, Maj7, Min7**). Pointing to the center resets to Major.

---

## Technical Highlights

* **Multithreaded Architecture:** The computer vision loop and Pygame rendering run on the main thread at 30 FPS, while a dedicated background thread handles real-time audio generation. Decoupling audio rendering prevents frame drops and audio crackling when hand-tracking inference spikes.
* **Low-Latency Synthesis (~11.6ms):** Tuned audio buffer chunking to 512 samples at 44.1kHz to reduce input-to-sound latency below perceptible levels for live playing.
* **Custom Waveform DSP:** Combines square-wave primary oscillators (35%) and triangle sub-harmonics (25%) through a `tanh` soft-clipping function to generate a warm, analog-style synth sound.
* **Smooth Portamento:** Implements continuous exponential phase accumulation with adjustable glide speeds (`0.08`) for seamless pitch slides between chord changes without audio popping.
* **Hysteresis Filtering:** Includes a 5-frame state buffer to filter out temporary MediaPipe tracking jitter and prevent accidental note mutes.

---

## Tech Stack

* **Language:** Python 3.10+
* **Vision & UI:** OpenCV, MediaPipe (`HandLandmarker`), Pygame
* **Audio & Processing:** NumPy, `pygame.mixer`, `threading`

---

## Quickstart

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/mukund-22/omnicord.git](https://github.com/mukund-22/omnicord.git)
   cd omnicord
