"""
Time-domain + frequency-domain feature extraction module.
Extracts 34 statistical features (18 time-domain + 16 frequency-domain)
from raw vibration signals.
"""

import numpy as np
import scipy.stats
import scipy.signal
import pywt

# ======================== Feature name definitions ======================== #

TIME_FEATURE_NAMES = [
    'time_mean', 'time_var', 'time_skew', 'time_kurtosis',
    'time_peak', 'time_rms', 'crest_factor', 'pulse_factor',
    'time_std', 'time_median', 'interquartile_range',
    'time_max', 'time_min', 'peak_to_peak',
    'shape_factor', 'clearance_factor', 'impulse_factor',
    'shannon_entropy',
]

FREQ_FEATURE_NAMES = [
    # Hilbert transform features
    'hilbert_amplitude_mean', 'hilbert_amplitude_std',
    'hilbert_frequency_mean', 'hilbert_frequency_std',
    # Spectral statistics features
    'spectral_centroid', 'spectral_spread', 'spectral_rolloff',
    'dominant_frequency', 'spectral_kurtosis', 'spectral_skewness',
    'spectral_entropy',
    # Frequency band energy ratios
    'band_energy_ratio_1', 'band_energy_ratio_2',
    'band_energy_ratio_3', 'band_energy_ratio_4',
    # Wavelet packet band energy entropy
    'wavelet_packet_energy_entropy',
]

FEATURE_NAMES = TIME_FEATURE_NAMES + FREQ_FEATURE_NAMES


def extract_time_features(signal):
    """
    Extract the 18 time-domain features.

    Args:
        signal: 1D numpy array

    Returns:
        numpy array of shape (18,)
    """
    epsilon = 1e-10
    features = []

    features.append(np.mean(signal))
    features.append(np.var(signal))
    features.append(scipy.stats.skew(signal))
    features.append(scipy.stats.kurtosis(signal))

    peak = np.max(np.abs(signal))
    features.append(peak)

    rms = np.sqrt(np.mean(signal ** 2))
    features.append(rms)

    features.append(peak / (rms + epsilon))            # crest_factor
    features.append(peak / (np.mean(np.abs(signal)) + epsilon))  # pulse_factor

    features.append(np.std(signal))
    features.append(np.median(signal))

    q75, q25 = np.percentile(signal, [75, 25])
    features.append(q75 - q25)  # IQR

    features.append(np.max(signal))
    features.append(np.min(signal))
    features.append(np.ptp(signal))  # peak_to_peak

    features.append(rms / (np.mean(np.abs(signal)) + epsilon))  # shape_factor

    clearance_factor = peak / ((np.mean(np.sqrt(np.abs(signal))) ** 2) + epsilon)
    features.append(clearance_factor)

    features.append(peak / (np.mean(np.abs(signal)) + epsilon))  # impulse_factor

    # Shannon entropy
    hist, _ = np.histogram(signal, bins=10)
    hist = hist / (np.sum(hist) + epsilon)
    shannon_entropy = -np.sum(hist * np.log(hist + epsilon))
    features.append(shannon_entropy)

    return np.array(features)


def extract_freq_features(signal, fs=25600):
    """
    Extract the 16 frequency-domain features (including the Hilbert
    transform features and the wavelet packet energy entropy).

    Args:
        signal: 1D numpy array
        fs: sampling frequency (Hz)

    Returns:
        numpy array of shape (16,)
    """
    epsilon = 1e-10
    features = []

    # Hilbert transform
    analytic_signal = scipy.signal.hilbert(signal)
    instantaneous_amplitude = np.abs(analytic_signal)
    instantaneous_phase = np.unwrap(np.angle(analytic_signal))
    instantaneous_frequency = np.diff(instantaneous_phase) / (2.0 * np.pi)

    features.append(np.mean(instantaneous_amplitude))
    features.append(np.std(instantaneous_amplitude))
    features.append(np.mean(instantaneous_frequency))
    features.append(np.std(instantaneous_frequency))

    # FFT (on the analytic signal)
    fft_vals = np.fft.fft(analytic_signal)
    fft_vals = fft_vals[:len(fft_vals) // 2]  # positive-frequency part
    fft_mag = np.abs(fft_vals)
    freqs = np.fft.fftfreq(len(signal), d=1.0 / fs)[:len(fft_vals)]

    # Spectral centroid
    spectral_centroid = np.sum(freqs * fft_mag) / (np.sum(fft_mag) + epsilon)
    features.append(spectral_centroid)

    # Spectral spread
    spectral_spread = np.sqrt(
        np.sum(((freqs - spectral_centroid) ** 2) * fft_mag) / (np.sum(fft_mag) + epsilon)
    )
    features.append(spectral_spread)

    # Spectral rolloff point (85%)
    cumsum_mag = np.cumsum(fft_mag)
    rolloff_idx = np.where(cumsum_mag >= 0.85 * cumsum_mag[-1])[0]
    spectral_rolloff = freqs[rolloff_idx[0]] if len(rolloff_idx) > 0 else 0
    features.append(spectral_rolloff)

    # Dominant frequency
    dominant_freq_idx = np.argmax(fft_mag)
    dominant_freq = freqs[dominant_freq_idx] if len(freqs) > 0 else 0
    features.append(dominant_freq)

    # Spectral kurtosis and skewness
    features.append(scipy.stats.kurtosis(fft_mag))
    features.append(scipy.stats.skew(fft_mag))

    # Spectral entropy
    normalized_fft = fft_mag / (np.sum(fft_mag) + epsilon)
    spectral_entropy = -np.sum(normalized_fft * np.log(normalized_fft + epsilon))
    features.append(spectral_entropy)

    # Band energy ratios (4 frequency bands)
    total_energy = np.sum(fft_mag ** 2) + epsilon
    n_bands = 4
    band_size = len(fft_mag) // n_bands
    for i in range(n_bands):
        start_idx = i * band_size
        end_idx = (i + 1) * band_size if i < n_bands - 1 else len(fft_mag)
        band_energy = np.sum(fft_mag[start_idx:end_idx] ** 2)
        features.append(band_energy / total_energy)

    features.append(extract_wavelet_packet_energy_entropy(signal))

    return np.array(features)


def extract_wavelet_packet_energy_entropy(signal, wavelet='db6', level=3):
    """
    Compute the wavelet packet band energy entropy.

    Decomposes the signal to the configured level, computes the energy
    fraction of every leaf-node sub-band, and then the normalized Shannon
    entropy. The more dispersed the energy, the larger the entropy.
    """
    epsilon = 1e-12
    try:
        wavelet_obj = pywt.Wavelet(wavelet)
        max_level = pywt.dwt_max_level(len(signal), wavelet_obj.dec_len)
        level = int(max(1, min(level, max_level)))

        wp = pywt.WaveletPacket(
            data=signal, wavelet=wavelet_obj, maxlevel=level, mode='symmetric'
        )
        leaf_nodes = wp.get_level(level, order='natural')
        energies = np.array(
            [np.sum(np.square(node.data)) for node in leaf_nodes],
            dtype=np.float64,
        )
        total_energy = np.sum(energies)
        if total_energy <= epsilon or len(energies) <= 1:
            return 0.0

        probabilities = energies / (total_energy + epsilon)
        entropy = -np.sum(probabilities * np.log(probabilities + epsilon))
        return float(entropy / np.log(len(probabilities)))
    except Exception:
        return 0.0


def extract_all_features(signal, fs=25600):
    """
    Extract all 34 features (18 time-domain + 16 frequency-domain).

    Args:
        signal: 1D numpy array
        fs: sampling frequency

    Returns:
        numpy array of shape (34,)
    """
    time_feat = extract_time_features(signal)
    freq_feat = extract_freq_features(signal, fs=fs)
    return np.concatenate([time_feat, freq_feat])
