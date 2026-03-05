"""
Generate a test audio file with silence and speech-like segments for VAD testing.
Usage: python create_test_audio.py [output.wav]
"""

import numpy as np
from scipy.io import wavfile
import sys

Fs = 16000
duration_total = 5.0  # seconds

# Segment structure: silence - speech - silence - speech - silence
segments = [
    (0.5, "silence"),
    (1.0, "speech"),
    (0.8, "silence"),
    (1.2, "speech"),
    (0.5, "silence"),
]

samples = []
for seg_dur, seg_type in segments:
    n = int(Fs * seg_dur)
    if seg_type == "silence":
        samples.append(np.zeros(n))
    else:
        # Voiced-like: 200 Hz sine (vowel-like)
        t = np.arange(n) / Fs
        samples.append(0.5 * np.sin(2 * np.pi * 200 * t))

signal = np.concatenate(samples).astype(np.float32)
# Normalize and convert to int16
signal = np.clip(signal, -1, 1)
signal_int = (signal * 32767).astype(np.int16)

out_path = sys.argv[1] if len(sys.argv) > 1 else "test_audio.wav"
wavfile.write(out_path, Fs, signal_int)
print(f"Created {out_path} ({duration_total}s, Fs={Fs} Hz)")
