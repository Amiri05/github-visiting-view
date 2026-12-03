# Signal studies

Personal profile and generative audio experiments.

![The shape of sound — a spectrogram of a synthetic, frequency-modulated audio signal](assets/spectrogram.png)

A study in sound, mathematics and visual form. The artwork is generated from layered synthetic harmonics and a Short-Time Fourier Transform (STFT), not drawn manually.

## Reproduce the artwork

```bash
python -m pip install -r requirements.txt
python src/generate_spectrogram.py
```

The generated banner is saved to `assets/spectrogram.png`.
