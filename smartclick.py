#!/usr/bin/env python3
"""
Dynamic Click Volume Adjuster - All-in-One Production Version
-------------------------------------------------------------
Features:
- RMS-based dynamic gain (quiet song -> quiet click, loud song -> louder click)
- Non-linear shaping of the gain curve
- Optional smoothing to avoid abrupt changes
- Lookahead to make click rise slightly before loud sections
- Normalization to preserve original click peak
"""

import librosa
import soundfile as sf
import numpy as np

# === CONFIGURATION ===
SONG_FILE = "song.wav"
CLICK_FILE = "click.wav"
OUTPUT_FILE = "click_adjusted.wav"

WINDOW_DURATION = 0.1  # seconds per RMS measurement
MIN_GAIN = 0.05        # lowest click gain in quiet sections - acts like a floor - Rush, Guru, Sertraline: 0.05, Doors: 0.08
SMOOTHING = 10          # number of RMS frames to average
SHAPE = 1           # non-linear shaping (lower = more contrast) Rush, Guru, Sertraline: 1, Doors: 2.5
LOOKAHEAD_SEC = 0.05   # seconds to lookahead

# === LOAD AUDIO ===
print("Loading audio files...")
song, sr = librosa.load(SONG_FILE, sr=None, mono=True)
click, _ = librosa.load(CLICK_FILE, sr=sr, mono=True)

# Trim to the shorter length
min_len = min(len(song), len(click))
song = song[:min_len]
click = click[:min_len]

# === COMPUTE SONG LOUDNESS (RMS) ===
frame_len = int(sr * WINDOW_DURATION)
hop_len = frame_len
rms = librosa.feature.rms(y=song, frame_length=frame_len, hop_length=hop_len)[0]
rms_norm = rms / np.max(rms)

# Optional smoothing
if SMOOTHING > 1:
    rms_smooth = np.convolve(rms_norm, np.ones(SMOOTHING)/SMOOTHING, mode="same")
else:
    rms_smooth = rms_norm

# === CREATE GAIN CURVE ===
shaped = rms_smooth ** SHAPE
gain_curve = MIN_GAIN + (1.0 - MIN_GAIN) * shaped

# === APPLY LOOKAHEAD ===
lookahead_frames = int(LOOKAHEAD_SEC / WINDOW_DURATION)
if lookahead_frames > 0:
    gain_curve = np.roll(gain_curve, -lookahead_frames)
    # pad the last frames to avoid wrap-around
    gain_curve[-lookahead_frames:] = gain_curve[-lookahead_frames-1]

# Stretch gain curve to per-sample
gain = np.repeat(gain_curve, hop_len)
gain = gain[:len(click)]

# === APPLY GAIN TO CLICK ===
click_adjusted = click * gain

# === NORMALIZE TO MATCH ORIGINAL CLICK PEAK ===
peak_original = np.max(np.abs(click))
peak_adjusted = np.max(np.abs(click_adjusted))
if peak_adjusted > 0:
    click_adjusted = click_adjusted * (peak_original / peak_adjusted)

# Optional safety clipping
click_adjusted = np.clip(click_adjusted, -1.0, 1.0)

# === WRITE OUTPUT ===
sf.write(OUTPUT_FILE, click_adjusted, sr)
print(f"✅ Done! Output written to: {OUTPUT_FILE}")
print("Settings used:")
print(f"  MIN_GAIN = {MIN_GAIN}, SHAPE = {SHAPE}, SMOOTHING = {SMOOTHING}, LOOKAHEAD_SEC = {LOOKAHEAD_SEC}")

import matplotlib.pyplot as plt

# Plot RMS and gain curve
time = np.arange(len(rms_smooth)) * WINDOW_DURATION
plt.figure(figsize=(10, 4))
plt.plot(time, rms_smooth, label='Song RMS (smoothed)')
plt.plot(time, gain_curve, label='Click Gain Curve', color='orange')
plt.xlabel("Time (s)")
plt.ylabel("Normalized Amplitude / Gain")
plt.title("Song RMS vs. Click Gain Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
