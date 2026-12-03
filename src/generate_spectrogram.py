from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.signal import stft

SAMPLE_RATE = 16_000
DURATION = 8
COLORS = ['#f5f2eb', '#e8ded3', '#c99b83', '#a65e45', '#573b33', '#242321']
COLORMAP = LinearSegmentedColormap.from_list('warm_ink', COLORS)


def generate_signal():
    t = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE
    frequency = 240 + 75 * np.sin(2 * np.pi * 0.32 * t) + 25 * np.sin(2 * np.pi * 0.8 * t)
    phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for n in range(1, 8):
        envelope = 0.65 + 0.35 * np.sin(2 * np.pi * (0.15 + n * 0.035) * t + n * 0.6)
        signal += envelope * np.sin(n * phase) / n**0.85
    counter_frequency = 420 + 90 * np.sin(2 * np.pi * 0.21 * t + 1.2)
    counter_phase = 2 * np.pi * np.cumsum(counter_frequency) / SAMPLE_RATE
    signal += 0.35 * np.sin(counter_phase)
    signal += 0.16 * np.sin(2 * counter_phase)
    signal *= np.sin(np.pi * t / DURATION)**0.35
    return signal / np.max(np.abs(signal))


def generate_spectrogram(signal):
    frequencies, times, z = stft(signal, fs=SAMPLE_RATE, window='hann', nperseg=1024, noverlap=768)
    magnitude = np.abs(z)
    peak = max(float(magnitude.max()), 1e-12)
    db = 20 * np.log10(np.maximum(magnitude / peak, 1e-8))
    return frequencies, times, db


def render(frequencies, times, db):
    paper, ink, muted = COLORS[0], COLORS[-1], '#77716a'
    fig = plt.figure(figsize=(12, 4.1), facecolor=paper)
    ax = fig.add_axes([0.055, 0.19, 0.89, 0.52], facecolor=paper)
    ax.pcolormesh(times, frequencies, db, shading='auto', cmap=COLORMAP,
                  vmin=-58, vmax=0, rasterized=True)
    ax.set_xlim(0, DURATION)
    ax.set_ylim(0, 2500)
    ax.set_axis_off()
    fig.text(0.055, 0.90, 'SIGNAL STUDIES     /     001', fontsize=8,
             color=muted, fontfamily='monospace')
    fig.text(0.055, 0.77, 'The shape of sound.', fontsize=26,
             color=ink, fontfamily='serif')
    fig.text(0.945, 0.78, 'SYNTHETIC AUDIO  /  STFT', fontsize=8,
             color=muted, fontfamily='monospace', ha='right')
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.145, 0.145],
                            transform=fig.transFigure, color='#d8d1c7', linewidth=0.7))
    fig.text(0.055, 0.073, f'0 — {DURATION} seconds', fontsize=9, color=muted)
    fig.text(0.945, 0.073, f'0 — 2.5 kHz     ·     {SAMPLE_RATE / 1000:g} kHz sampling',
             fontsize=9, color=muted, ha='right')
    output = Path(__file__).resolve().parents[1] / 'assets' / 'spectrogram.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=paper)
    plt.close(fig)
    print(f'Saved: {output}')


if __name__ == '__main__':
    signal = generate_signal()
    frequencies, times, db = generate_spectrogram(signal)
    render(frequencies, times, db)
