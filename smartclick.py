#!/usr/bin/env python3
"""
Dynamic Click Volume Adjuster
-----------------------------
Takes two WAV files:
  - song.wav: the full mix or backing track
  - click.wav: your click track

Outputs:
  - click_adjusted.wav: same click, but with volume varying based on song loudness
"""

import librosa
import soundfile as sf
import numpy as np

# === CONFIGURATION ===
SONG_FILE = "song.wav"
CLICK_FILE = "click.wav"
OUTPUT_FILE = "click_adjusted.wav"

WINDOW_DURATION = 0.1  # seconds per loudness measurement
SENSITIVITY = 0.6      # how strongly the click reacts (0–1 typical) was 0.6
MIN_GAIN = 0.3          # prevent click from getting too quiet
SMOOTHING = 3           # number of windows to average for smoother gain


# === LOAD AUDIO ===
print("Loading audio files...")
song, sr = librosa.load(SONG_FILE, sr=None, mono=True)
click, _ = librosa.load(CLICK_FILE, sr=sr, mono=True)

# Pad shorter file if needed
min_len = min(len(song), len(click))
song = song[:min_len]
click = click[:min_len]

# === COMPUTE SONG LOUDNESS (RMS) ===
print("Analyzing song loudness...")
frame_len = int(sr * WINDOW_DURATION)
hop_len = frame_len
rms = librosa.feature.rms(y=song, frame_length=frame_len, hop_length=hop_len)[0]

# Normalize to [0,1]
rms_norm = rms / np.max(rms)

# Optional smoothing
if SMOOTHING > 1:
    rms_smooth = np.convolve(rms_norm, np.ones(SMOOTHING)/SMOOTHING, mode="same")
else:
    rms_smooth = rms_norm

# === CREATE GAIN CURVE ===
print("Generating dynamic gain curve...")
gain_curve = 1.0 - SENSITIVITY * rms_smooth
gain_curve = np.clip(gain_curve, MIN_GAIN, 1.0)

# Stretch to match the number of samples
gain = np.repeat(gain_curve, hop_len)
gain = gain[:len(click)]

# === APPLY TO CLICK ===
print("Applying gain to click track...")
click_adjusted = click * gain

# === WRITE OUTPUT ===
sf.write(OUTPUT_FILE, click_adjusted, sr)
print(f"✅ Done! Output written to: {OUTPUT_FILE}")

