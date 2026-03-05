"""
COE216 - Assignment 3: VAD and Voiced/Unvoiced Analysis in Sound Signals

Voice Activity Detection (VAD) separates meaningful speech from silence/noise.
Voiced/Unvoiced (V/UV) classification distinguishes vowels from consonants using
Energy and Zero-Crossing Rate (ZCR).
"""

import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# PARAMETERS (as specified in assignment)
# =============================================================================
FRAME_DURATION_MS = 20          # 20ms windows
OVERLAP_RATIO = 0.5             # 50% overlap (10ms step)
NOISE_REGION_MS = 150           # 100-200ms for noise estimation (using 150ms)
NOISE_MARGIN = 1.5              # Multiplier for dynamic threshold
HANGOVER_FRAMES = 4             # 3-4 windows for fluency check
MEDIAN_FILTER_SIZE = 5          # For cleaning momentary errors


def load_and_normalize(wav_path: str):
    """Load WAV file and normalize amplitude to [-1, 1] range."""
    fs, data = wavfile.read(wav_path)
    # Convert to float and normalize
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    # If stereo, take first channel
    if len(data.shape) > 1:
        data = data[:, 0]
    return data, fs


def frame_signal(signal_data: np.ndarray, fs: int):
    """
    Split signal into 20ms frames with 50% overlap.
    Returns: (frames, frame_len, hop_len)
    """
    frame_len = int(FRAME_DURATION_MS * fs / 1000)
    hop_len = int(frame_len * OVERLAP_RATIO)  # 10ms step
    num_frames = 1 + (len(signal_data) - frame_len) // hop_len

    # Hamming window to reduce spectral leakage
    hamming = np.hamming(frame_len)

    frames = np.zeros((num_frames, frame_len))
    for i in range(num_frames):
        start = i * hop_len
        end = start + frame_len
        if end > len(signal_data):
            pad = end - len(signal_data)
            frame_data = np.pad(signal_data[start:], (0, pad), mode='constant', constant_values=0)
        else:
            frame_data = signal_data[start:end]
        frames[i] = frame_data * hamming

    return frames, frame_len, hop_len


def compute_frame_energy(frames: np.ndarray) -> np.ndarray:
    """
    Compute squared energy per frame.
    Formula: E = sum_{n=0}^{N-1} x[n]^2
    (Squared sum of samples in each window; RMS = sqrt(E/N))
    """
    return np.sum(frames ** 2, axis=1)


def compute_zcr(frames: np.ndarray) -> np.ndarray:
    """
    Zero-Crossing Rate: number of sign changes per frame, normalized by frame length.
    """
    zcr = np.zeros(len(frames))
    for i, frame in enumerate(frames):
        signs = np.sign(frame)
        signs[signs == 0] = 1  # avoid zeros
        zero_crossings = np.sum(np.abs(np.diff(signs))) / 2
        zcr[i] = zero_crossings / len(frame)
    return zcr


def vad_decision(
    energy: np.ndarray,
    noise_threshold: float,
    hangover_frames: int = HANGOVER_FRAMES,
    median_size: int = MEDIAN_FILTER_SIZE,
) -> np.ndarray:
    """
    VAD decision: 1 = speech, 0 = silence.
    Includes hangover and median filtering.
    """
    raw_decision = (energy > noise_threshold).astype(int)

    # Hangover: if 3-4 preceding frames are speech, keep current as speech
    decision = raw_decision.copy()
    for i in range(1, len(decision)):
        if raw_decision[i] == 0:
            lookback = min(i, hangover_frames)
            if np.sum(raw_decision[i - lookback:i]) >= lookback - 1:
                decision[i] = 1

    # Median filter to remove momentary clicks
    decision = signal.medfilt(decision, kernel_size=median_size).astype(int)

    return decision


def voiced_unvoiced_decision(
    energy: np.ndarray,
    zcr: np.ndarray,
    vad_mask: np.ndarray,
) -> np.ndarray:
    """
    Voiced (1) vs Unvoiced (0) for speech frames only.
    Voiced: High Energy, Low ZCR (vowels)
    Unvoiced: Low Energy, High ZCR (S, Ş, F, etc.)
    """
    # Compute thresholds from speech regions only
    speech_energy = energy[vad_mask == 1]
    speech_zcr = zcr[vad_mask == 1]

    if len(speech_energy) == 0:
        return np.zeros_like(vad_mask)

    e_median = np.median(speech_energy)
    zcr_median = np.median(speech_zcr)

    # Voiced: Energy > threshold AND ZCR < threshold
    e_thresh = e_median * 0.5
    zcr_thresh = zcr_median * 1.2

    vuv = np.zeros_like(vad_mask, dtype=int)
    speech_idx = np.where(vad_mask == 1)[0]
    for i in speech_idx:
        if energy[i] > e_thresh and zcr[i] < zcr_thresh:
            vuv[i] = 1  # Voiced

    return vuv


def concatenate_speech_frames(
    signal_data: np.ndarray,
    vad_mask: np.ndarray,
    frame_len: int,
    hop_len: int,
) -> np.ndarray:
    """Extract and concatenate speech frames into output signal."""
    output_segments = []
    in_speech = False
    segment_start = 0

    for i in range(len(vad_mask)):
        if vad_mask[i] == 1:
            start = i * hop_len
            end = start + frame_len
            if not in_speech:
                segment_start = start
                in_speech = True
        else:
            if in_speech:
                # End of speech segment
                start = segment_start
                end = (i - 1) * hop_len + frame_len
                output_segments.append(signal_data[start:min(end, len(signal_data))])
                in_speech = False

    if in_speech:
        end = (len(vad_mask) - 1) * hop_len + frame_len
        output_segments.append(signal_data[segment_start:min(end, len(signal_data))])

    if not output_segments:
        return np.array([], dtype=signal_data.dtype)
    return np.concatenate(output_segments)


def frames_to_time_mask(
    mask: np.ndarray,
    hop_len: int,
    frame_len: int,
    total_samples: int,
    fs: int,
) -> np.ndarray:
    """Convert frame-based mask to sample-based for plotting."""
    t = np.arange(total_samples) / fs
    frame_times = np.arange(len(mask)) * hop_len / fs
    mask_samples = np.zeros(total_samples)
    for i in range(len(mask)):
        start = i * hop_len
        end = min(start + frame_len, total_samples)
        mask_samples[start:end] = mask[i]
    return mask_samples


def plot_results(
    signal_data: np.ndarray,
    energy: np.ndarray,
    zcr: np.ndarray,
    vad_mask: np.ndarray,
    vuv_mask: np.ndarray,
    fs: int,
    frame_len: int,
    hop_len: int,
    output_path: str = "analysis_output.png",
):
    """
    Create figure with 3 subplots:
    1. Original audio (time domain)
    2. Energy and ZCR per frame
    3. VAD and V/UV regions overlaid with colors
    """
    n_frames = len(energy)
    duration = len(signal_data) / fs
    t_audio = np.arange(len(signal_data)) / fs
    t_frames = (np.arange(n_frames) * hop_len + frame_len / 2) / fs

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Subplot 1: Original audio
    axes[0].plot(t_audio, signal_data, color='#2c3e50', linewidth=0.5, alpha=0.8)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Original Audio Signal (Time Domain)')
    axes[0].set_xlim(0, duration)
    axes[0].grid(True, alpha=0.3)

    # Subplot 2: Energy and ZCR
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    line1, = ax2.plot(t_frames, energy, color='#3498db', linewidth=1.5, label='Energy')
    line2, = ax2_twin.plot(t_frames, zcr, color='#e74c3c', linewidth=1.5, label='ZCR', alpha=0.8)
    ax2.set_ylabel('Energy (squared sum)', color='#3498db')
    ax2_twin.set_ylabel('Zero-Crossing Rate', color='#e74c3c')
    ax2.set_title('Window-based Energy and ZCR')
    ax2.set_xlim(0, duration)
    ax2.grid(True, alpha=0.3)
    ax2.legend(handles=[line1, line2], loc='upper right')

    # Subplot 3: VAD and V/UV regions
    ax3 = axes[2]
    ax3.plot(t_audio, signal_data, color='#34495e', linewidth=0.5, alpha=0.6)

    # Build colored regions
    for i in range(n_frames):
        t_start = i * hop_len / fs
        t_end = (i * hop_len + frame_len) / fs
        if vad_mask[i] == 0:
            ax3.axvspan(t_start, t_end, alpha=0.25, color='gray', label='Silence' if i == 0 else '')
        elif vuv_mask[i] == 1:
            ax3.axvspan(t_start, t_end, alpha=0.35, color='#27ae60', label='Voiced' if i == 1 else '')
        else:
            ax3.axvspan(t_start, t_end, alpha=0.35, color='#f39c12', label='Unvoiced' if i == 2 else '')

    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Amplitude')
    ax3.set_title('VAD and Voiced/Unvoiced Regions (Green: Voiced, Yellow: Unvoiced, Gray: Silence)')
    ax3.set_xlim(0, duration)
    ax3.grid(True, alpha=0.3)

    # Single legend for subplot 3
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', alpha=0.35, label='Silence'),
        Patch(facecolor='#27ae60', alpha=0.35, label='Voiced'),
        Patch(facecolor='#f39c12', alpha=0.35, label='Unvoiced'),
    ]
    ax3.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='VAD and Voiced/Unvoiced Analysis')
    parser.add_argument('input_wav', help='Input WAV file path')
    parser.add_argument('--output-dir', default='.', help='Output directory for results')
    parser.add_argument('--noise-ms', type=int, default=NOISE_REGION_MS, help='Noise estimation region (ms)')
    parser.add_argument('--margin', type=float, default=NOISE_MARGIN, help='Noise threshold margin')
    args = parser.parse_args()

    input_path = Path(args.input_wav)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and normalize
    signal_data, fs = load_and_normalize(str(input_path))
    orig_duration = len(signal_data) / fs
    print(f"Loaded: {input_path}, Fs={fs} Hz, duration={orig_duration:.2f}s")

    # Frame signal
    frames, frame_len, hop_len = frame_signal(signal_data, fs)
    print(f"Frames: {len(frames)}, frame_len={frame_len}, hop_len={hop_len}")

    # Energy and ZCR
    energy = compute_frame_energy(frames)
    zcr = compute_zcr(frames)

    # Dynamic noise threshold from first 100-200ms
    noise_frames = int(args.noise_ms * fs / 1000 / hop_len)
    noise_frames = min(noise_frames, len(energy) // 2)
    noise_energy = np.mean(energy[:noise_frames])
    noise_threshold = noise_energy * args.margin
    print(f"Noise threshold: {noise_threshold:.6f} (noise_avg={noise_energy:.6f}, margin={args.margin})")

    # VAD
    vad_mask = vad_decision(energy, noise_threshold)
    speech_ratio = np.sum(vad_mask) / len(vad_mask)
    print(f"VAD: {np.sum(vad_mask)}/{len(vad_mask)} frames are speech ({speech_ratio*100:.1f}%)")

    # Voiced/Unvoiced
    vuv_mask = voiced_unvoiced_decision(energy, zcr, vad_mask)
    voiced_count = np.sum((vad_mask == 1) & (vuv_mask == 1))
    unvoiced_count = np.sum((vad_mask == 1) & (vuv_mask == 0))
    print(f"Voiced frames: {voiced_count}, Unvoiced frames: {unvoiced_count}")

    # Output compressed audio
    output_signal = concatenate_speech_frames(signal_data, vad_mask, frame_len, hop_len)
    out_wav_path = output_dir / f"{input_path.stem}_vad_output.wav"
    if len(output_signal) > 0:
        wavfile.write(
            str(out_wav_path),
            fs,
            (output_signal * 32767).astype(np.int16),
        )
        out_duration = len(output_signal) / fs
        compression = (1 - out_duration / orig_duration) * 100
        print(f"Output WAV: {out_wav_path}")
        print(f"Original: {orig_duration:.2f}s -> Output: {out_duration:.2f}s")
        print(f"Compression: {compression:.1f}%")
    else:
        print("No speech detected - output WAV not created.")

    # Visualization
    plot_path = output_dir / "analysis_output.png"
    plot_results(
        signal_data, energy, zcr, vad_mask, vuv_mask,
        fs, frame_len, hop_len, str(plot_path),
    )

    # ZCR and Energy table for S, Ş, F vs A, O, U (report reference)
    print("\n--- Reference: ZCR and Energy for different phonemes ---")
    print("(Record letters S/Ş/F and A/O/U separately and run analysis to get values)")
    print("Expected: S,Ş,F -> HIGH ZCR, LOW Energy | A,O,U -> LOW ZCR, HIGH Energy")


if __name__ == "__main__":
    main()
