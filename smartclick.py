#!/usr/bin/env python3
"""
Dynamic Click Volume Adjuster with Lookahead
--------------------------------------------
Features:
- RMS-based dynamic gain (quiet song → quiet click, loud song → louder click)
- Non-linear shaping of the gain curve
- Optional smoothing to avoid abrupt changes
- Lookahead to make click rise slightly before loud sections
- Makeup gain to set final monitoring level
- Safety clipping
- Dual-axis visualization with dB axis dynamically padded
"""

import librosa
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

# === CONFIGURATION ===
SONG_FILE = "song.wav"
CLICK_FILE = "click.wav"
OUTPUT_FILE = "click_adjusted.wav"

WINDOW_DURATION = 0.1  # seconds per RMS measurement

MIN_GAIN = 0.2         # lowest click gain in quiet sections
SMOOTHING = 50         # number of RMS frames to average
SHAPE = 2            # non-linear shaping (higher = more contrast)
LOOKAHEAD_SEC = 0.05   # seconds to lookahead
MAKEUP_GAIN_DB = 22.0  # overall gain for monitoring

"""
Rush, Guru, Sertraline, Oblivion
--------------------------------
MIN_GAIN  0.3
SMOOTHINGg 3
SHAPE 1.0
MAKEUP_GAIN_DB 13.0

Doors - Rehearsal 1
-------------------
MIN_GAIN 0.2
SMOOTHING 3
SHAPE 1.0
MAKEUP_GAIN_DB 5.0

Doors - Rehearsal 2
-------------------
MIN_GAIN 0.1
SMOOTHING 100 (seriously)
SHAPE 1.0
MAKEUP_GAIN_DB 25.0

Rush - Rehearsal 2
--------------------------------
MIN_GAIN  0.2
SMOOTHING 10
SHAPE 3.0
MAKEUP_GAIN_DB 22.0

Rush cl (click limited version) - Rehearsal 2
---------------------------------------------
MIN_GAIN  0.2
SMOOTHING 10
SHAPE 1.0
MAKEUP_GAIN_DB 22.0

Guru - Rehearsal 2
-------------------
MIN_GAIN  0.2
SMOOTHING 10
SHAPE 1.0
MAKEUP_GAIN_DB 22.0

Setraline - Rehearsal 2
-----------------------
MIN_GAIN = 0.2         # lowest click gain in quiet sections
SMOOTHING = 25         # number of RMS frames to average
SHAPE = 2.0            # non-linear shaping (higher = more contrast)
LOOKAHEAD_SEC = 0.05   # seconds to lookahead
MAKEUP_GAIN_DB = 20.0  # overall gain for monitoring

Sertraline cl (click limited version) - Rehearsal 2
---------------------------------------------------
MIN_GAIN = 0.25         # lowest click gain in quiet sections
SMOOTHING = 50         # number of RMS frames to average
SHAPE = 2            # non-linear shaping (higher = more contrast)
LOOKAHEAD_SEC = 0.05   # seconds to lookahead
MAKEUP_GAIN_DB = 20.0

"""
# === LOAD AUDIO ===
print("Loading audio files...")
song, sr = librosa.load(SONG_FILE, sr=None, mono=True)
click, _ = librosa.load(CLICK_FILE, sr=sr, mono=True)

# Trim to shorter length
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
    gain_curve[-lookahead_frames:] = gain_curve[-lookahead_frames-1]

# Stretch gain curve to per-sample
gain = np.repeat(gain_curve, hop_len)
gain = gain[:len(click)]

# === APPLY GAIN TO CLICK ===
click_adjusted = click * gain

# === APPLY MAKEUP GAIN ===
makeup_gain = 10 ** (MAKEUP_GAIN_DB / 20)
click_adjusted *= makeup_gain

# === SAFETY CLIP ===
click_adjusted = np.clip(click_adjusted, -1.0, 1.0)

# === WRITE OUTPUT ===
sf.write(OUTPUT_FILE, click_adjusted, sr)
print(f"✅ Done! Output written to: {OUTPUT_FILE}")
print("Settings used:")
print(f"  MIN_GAIN = {MIN_GAIN}, SHAPE = {SHAPE}, SMOOTHING = {SMOOTHING}, LOOKAHEAD_SEC = {LOOKAHEAD_SEC}, MAKEUP_GAIN_DB = {MAKEUP_GAIN_DB}")

# === DUAL-AXIS VISUALIZATION (OUTPUT IN dBFS) ===
time = np.arange(len(rms_smooth)) * WINDOW_DURATION

fig, ax1 = plt.subplots(figsize=(10,4))

# Left axis: song RMS and relative dynamics
ax1.plot(time, rms_smooth, label='Song RMS (smoothed)', color='green')
ax1.plot(time, gain_curve, label='Relative Click Dynamics', color='blue')
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Normalized amplitude / relative gain")
ax1.set_ylim(0, 1)

# Right axis: click output in dBFS based on original click peak
click_peak = np.max(np.abs(click))
gain_curve_output_actual = gain_curve * makeup_gain * click_peak
# Clip small epsilon to avoid log(0)
gain_curve_output_actual = np.clip(gain_curve_output_actual, 1e-9, 1.0)
gain_curve_output_db = 20 * np.log10(gain_curve_output_actual)

ax2 = ax1.twinx()
ax2.plot(time, gain_curve_output_db, label=f'Click Output (+{MAKEUP_GAIN_DB} dB)', color='orange', alpha=0.8)
ax2.set_ylabel("Click Output Level (dBFS)")

# === DYNAMIC PADDING FOR Y-AXIS ===
padding_db = 4.0
min_db = np.min(gain_curve_output_db) - padding_db
max_db = np.max(gain_curve_output_db) + padding_db
# Ensure sensible bounds
min_db = min(min_db, -30)
max_db = max(max_db, 0)
ax2.set_ylim(min_db, max_db)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.title("Click Dynamics vs Song RMS (with Makeup Gain, Output in dBFS)")
plt.grid(True)
plt.tight_layout()
plt.show()

# === OPTIONAL: Print RMS of adjusted click for reference ===
rms_click_output = np.sqrt(np.mean(click_adjusted**2))
rms_db = 20 * np.log10(rms_click_output + 1e-9)
print(f"Adjusted click RMS: {rms_db:.1f} dBFS")
