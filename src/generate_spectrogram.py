
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import chirp, stft

SAMPLE_RATE = 16_000
DURATION = 8


def generate_signal():
    t = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE

    fundamental = chirp(t, f0=220, f1=880, t1=DURATION)
    harmonic = 0.5 * chirp(t, f0=440, f1=1760, t1=DURATION)
    descending = 0.35 * chirp(t, f0=1600, f1=300, t1=DURATION)

    return fundamental + harmonic + descending


def generate_spectrogram(signal):
    frequencies, times, z = stft(
        signal,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=1024,
        noverlap=768,
    )

    magnitude = np.abs(z)
    db = 20 * np.log10(
        np.maximum(magnitude / magnitude.max(), 1e-8)
    )

    return frequencies, times, db


def render(frequencies, times, db):
    fig, ax = plt.subplots(
        figsize=(12, 4),
        facecolor="#111820"
    )

    ax.pcolormesh(
        times, frequencies, db,
        shading="auto",
        cmap="magma",
        vmin=-65,
        vmax=0,
    )

    ax.set_ylim(0, 2500)
    ax.set_xlim(0, DURATION)
    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("Frequency (Hz)", color="white")
    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    output = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "spectrogram.png"
    )

    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Saved: {output}")


if __name__ == "__main__":
    signal = generate_signal()
    frequencies, times, db = generate_spectrogram(signal)
    render(frequencies, times, db)