"""Waveform augmentation for the CTC training (speed perturbation + additive noise).
The noise part follows the idea of Oliver's _augment_waveform (SNR 25-35 dB)."""
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly

SNR_RANGE = (25.0, 35.0)          # dB, same range as in Oliver's Whisper augmentation

def speed_perturb(x, speed):
    """Change the speaking rate (and pitch) by resampling: speed 1.1 = 10 % faster / shorter."""
    if speed == 1.0:
        return x
    fr = Fraction(str(speed)).limit_denominator(20)
    return resample_poly(x, fr.denominator, fr.numerator).astype(np.float32)

def add_noise(x, snr_db, rng):
    rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
    noise = rng.normal(0.0, rms / (10 ** (snr_db / 20)), size=x.shape).astype(np.float32)
    return x + noise

def norm_audio(x):                # same per-clip normalisation as asr_common.load_audio
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)

class AugDataset:
    """Wraps an ASRDataset; a new random augmentation is drawn every time a clip is used."""
    def __init__(self, base, speeds=(0.9, 1.0, 1.1), p_noise=0.5, seed=0):
        self.base, self.speeds, self.p_noise = base, list(speeds), p_noise
        self.rng = np.random.default_rng(seed)
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        x, labels = self.base[i]
        x = speed_perturb(x, float(self.rng.choice(self.speeds)))
        if self.rng.random() < self.p_noise:
            x = add_noise(x, float(self.rng.uniform(*SNR_RANGE)), self.rng)
        return norm_audio(x), labels
