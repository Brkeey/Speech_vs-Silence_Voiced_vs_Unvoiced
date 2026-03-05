"""
Analyze ZCR and Energy for specific phonemes (S, Ş, F vs A, O, U).
Use: Record each letter separately (e.g., "ssss", "aaaa") and run:
  python analyze_phonemes.py s_recording.wav a_recording.wav o_recording.wav ...

Or analyze a single file and manually segment/label.
"""

import sys
import numpy as np
from pathlib import Path

# Import from main module
from vad_voiced_unvoiced import (
    load_and_normalize,
    frame_signal,
    compute_frame_energy,
    compute_zcr,
)


def analyze_file(wav_path: str, label: str = None):
    """Compute mean ZCR and Energy for speech frames in a file."""
    data, fs = load_and_normalize(wav_path)
    frames, frame_len, hop_len = frame_signal(data, fs)
    energy = compute_frame_energy(frames)
    zcr = compute_zcr(frames)
    # Use top 50% energy frames (assume those are the phoneme, not silence)
    threshold = np.median(energy)
    speech_mask = energy > threshold
    if np.sum(speech_mask) == 0:
        speech_mask = np.ones(len(energy), dtype=bool)
    e_mean = np.mean(energy[speech_mask])
    z_mean = np.mean(zcr[speech_mask])
    name = label or Path(wav_path).stem
    return name, e_mean, z_mean


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_phonemes.py <file1> [label1] <file2> [label2] ...")
        print("Example: python analyze_phonemes.py s.wav S f.wav F a.wav A o.wav O")
        sys.exit(1)

    args = sys.argv[1:]
    results = []
    i = 0
    while i < len(args):
        path = args[i]
        label = args[i + 1] if i + 1 < len(args) and not args[i + 1].endswith('.wav') else None
        if label and label.endswith('.wav'):
            label = None
        try:
            name, e, z = analyze_file(path, label)
            results.append((name, e, z))
        except Exception as ex:
            print(f"Error processing {path}: {ex}")
        i += 2 if label else 1

    print("\nPhoneme | Energy (mean) | ZCR (mean)")
    print("-" * 45)
    for name, e, z in results:
        print(f"{name:7} | {e:12.6f} | {z:.4f}")
