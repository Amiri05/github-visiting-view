
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import chirp, stft

SAMPLE_RATE = 16_000
DURATION = 8
COLORS = [
    "#0b1516",
    "#102b29",
    "#21665a",
    "#64b89c",
    "#d6f5c4",
]

COLORMAP = LinearSegmentedColormap.from_list(
    "forest_signal", COLORS
)


def generate_signal():
    t = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE

    frequency = (
        240
        + 75 * np.sin(2 * np.pi * 0.32 * t)
        + 25 * np.sin(2 * np.pi * 0.8 * t)
    )

    phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE

    signal = np.zeros_like(t)

    for n in range(1, 8):
        envelope = 0.65 + 0.35 * np.sin(
            2 * np.pi * (0.15 + n * 0.035) * t + n * 0.6
        )

        signal += envelope * np.sin(n * phase) / n**0.85

    # Secondary melodic structure
    counter_frequency = 420 + 90 * np.sin(
        2 * np.pi * 0.21 * t + 1.2
    )

    counter_phase = (
        2 * np.pi * np.cumsum(counter_frequency) / SAMPLE_RATE
    )

    signal += 0.35 * np.sin(counter_phase)
    signal += 0.16 * np.sin(2 * counter_phase)

    # Fade in and out
    signal *= np.sin(np.pi * t / DURATION)**0.35

    return signal / np.max(np.abs(signal))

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
        figsize=(12, 3.5),
        facecolor=COLORS[0]
    )

    fig.subplots_adjust(
        left=0, right=1, bottom=0, top=1
    )

    ax.pcolormesh(
        times,
        frequencies,
        db,
        shading="auto",
        cmap=COLORMAP,
        vmin=-65,
        vmax=0,
    )

    ax.set_ylim(0, 2500)
    ax.set_xlim(0, DURATION)
    ax.set_axis_off()

    output = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "spectrogram.png"
    )

    output.parent.mkdir(exist_ok=True)

    fig.savefig(
        output,
        dpi=160,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    signal = generate_signal()
    frequencies, times, db = generate_spectrogram(signal)
    render(frequencies, times, db)