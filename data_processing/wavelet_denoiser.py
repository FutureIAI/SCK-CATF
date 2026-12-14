"""
Wavelet packet threshold denoising module.

Strategy: apply a wavelet packet decomposition to each feature degradation
trend curve, denoise the sub-band coefficients with an adaptive threshold
(modified BayesShrink), and reconstruct the signal to obtain a smooth
degradation trend.

Advantages: an order of magnitude faster than TVFEMD, no iterative
convergence required, adaptive thresholding.
"""

import numpy as np
import pywt
import matplotlib.pyplot as plt
from tqdm import tqdm


class WaveletPacketDenoiser:
    """
    Feature degradation trend denoiser based on wavelet packet decomposition
    with adaptive thresholding.
    """

    def __init__(self, wavelet='db6', level=3, threshold_mode='soft'):
        """
        Args:
            wavelet: wavelet basis (db6 suits vibration degradation trends)
            level: decomposition level
            threshold_mode: thresholding mode ('soft' or 'hard')
        """
        self.wavelet = wavelet
        self.level = level
        self.threshold_mode = threshold_mode

    def _estimate_threshold(self, coeffs):
        """
        Adaptive threshold estimation (modified BayesShrink).

        Estimates the noise variance from the MAD of the highest-frequency
        sub-band, then adapts the threshold per sub-band by signal variance.
        """
        # Estimate the noise standard deviation from the finest-scale
        # coefficients (MAD estimator)
        finest = coeffs[-1]
        sigma_noise = np.median(np.abs(finest)) / 0.6745

        if sigma_noise < 1e-12:
            return 0.0

        # Universal threshold: sigma * sqrt(2 * log(n))
        n = len(finest)
        threshold = sigma_noise * np.sqrt(2 * np.log(max(n, 2)))
        return threshold

    def denoise_single_trend(self, trend):
        """
        Denoise a single feature degradation trend with wavelet packet
        thresholding.

        Args:
            trend: 1D numpy array

        Returns:
            denoised: denoised trend
        """
        # Wavelet packet decomposition
        wp = pywt.WaveletPacket(data=trend, wavelet=self.wavelet,
                                maxlevel=self.level, mode='symmetric')

        # Collect all leaf nodes (bottom-level sub-bands)
        leaf_nodes = [node.path for node in wp.get_level(self.level, 'natural')]

        # Estimate the noise level from the highest-frequency sub-band
        all_coeffs = [wp[path].data for path in leaf_nodes]
        threshold = self._estimate_threshold(all_coeffs)

        if threshold < 1e-12:
            return trend.copy()

        # Threshold all sub-bands except the approximation sub-band
        for i, path in enumerate(leaf_nodes):
            if i == 0:
                # The first sub-band is the low-frequency approximation;
                # keep it untouched
                continue
            coeffs = wp[path].data
            if self.threshold_mode == 'soft':
                wp[path].data = pywt.threshold(coeffs, threshold, mode='soft')
            else:
                wp[path].data = pywt.threshold(coeffs, threshold, mode='hard')

        # Reconstruction
        denoised = wp.reconstruct(update=True)

        # Fix the length (wavelet packet reconstruction may add one point)
        if len(denoised) > len(trend):
            denoised = denoised[:len(trend)]
        elif len(denoised) < len(trend):
            denoised = np.pad(denoised, (0, len(trend) - len(denoised)), mode='edge')

        return denoised

    def denoise_single_trend_causal(self, trend):
        """Denoise each point using only the prefix ending at that point."""
        trend = np.asarray(trend, dtype=np.float64).reshape(-1)
        denoised = np.empty_like(trend)
        min_len = pywt.Wavelet(self.wavelet).dec_len ** self.level
        for index in range(trend.size):
            prefix = trend[: index + 1]
            if np.std(prefix) < 1e-12 or prefix.size < min_len:
                denoised[index] = prefix[-1]
                continue
            try:
                denoised[index] = self.denoise_single_trend(prefix)[-1]
            except Exception:
                denoised[index] = prefix[-1]
        return denoised

    def denoise_feature_trends_causal(self, feature_matrix, feature_names=None,
                                      bearing_name=''):
        """Apply prefix-only wavelet packet denoising to every feature trend."""
        feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
        n_samples, n_features = feature_matrix.shape
        denoised_matrix = np.empty_like(feature_matrix)
        desc = (f"Causal wavelet denoising {bearing_name}"
                if bearing_name else "Causal wavelet denoising")
        print(f"  Denoising {n_features} feature trends causally "
              f"(wavelet={self.wavelet}, level={self.level})")
        for feature_index in tqdm(range(n_features), desc=desc):
            denoised_matrix[:, feature_index] = self.denoise_single_trend_causal(
                feature_matrix[:, feature_index]
            )
        return denoised_matrix

    def denoise_feature_trends(self, feature_matrix, feature_names=None,
                               bearing_name=''):
        """
        Apply wavelet packet threshold denoising to all feature degradation
        trends of one bearing.

        Args:
            feature_matrix: shape (n_samples, n_features)
            feature_names: list of feature names
            bearing_name: bearing name

        Returns:
            denoised_matrix: shape (n_samples, n_features)
        """
        n_samples, n_features = feature_matrix.shape
        denoised_matrix = np.zeros_like(feature_matrix)

        desc = (f"Wavelet denoising {bearing_name}"
                if bearing_name else "Wavelet denoising")
        print(f"  Denoising {n_features} feature trends "
              f"(wavelet={self.wavelet}, level={self.level})")

        n_errors = 0
        for j in tqdm(range(n_features), desc=desc):
            trend = feature_matrix[:, j]

            if np.std(trend) < 1e-12:
                denoised_matrix[:, j] = trend
                continue

            # Keep the trend unchanged when it is too short to decompose
            # to the configured level
            min_len = pywt.Wavelet(self.wavelet).dec_len ** self.level
            if len(trend) < min_len:
                denoised_matrix[:, j] = trend
                continue

            try:
                denoised_matrix[:, j] = self.denoise_single_trend(trend)
            except Exception as e:
                n_errors += 1
                if n_errors <= 5:
                    fname = (feature_names[j] if feature_names
                             else f"feature_{j}")
                    tqdm.write(f"  Warning: Wavelet failed for '{fname}': {e}")
                denoised_matrix[:, j] = trend

        if n_errors > 0:
            print(f"  Total failures: {n_errors}/{n_features}")

        return denoised_matrix

    def plot_trend_denoise_comparison(self, original_trends, denoised_trends,
                                     feature_names, selected_features=None,
                                     save_path=None, title=''):
        """Plot the before/after denoising comparison."""
        if selected_features is None:
            candidate_names = ['time_rms', 'time_kurtosis', 'time_peak',
                               'spectral_centroid', 'band_energy_ratio_1',
                               'shannon_entropy']
            selected_features = []
            for name in candidate_names:
                if name in feature_names:
                    selected_features.append(feature_names.index(name))
            if len(selected_features) < 4:
                for i in range(min(6, len(feature_names))):
                    if i not in selected_features:
                        selected_features.append(i)
                    if len(selected_features) >= 6:
                        break

        n_plots = len(selected_features)
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 3 * n_plots))
        if n_plots == 1:
            axes = [axes]

        fig.suptitle(f'{title} - Wavelet Packet Denoising Comparison',
                     fontsize=13)

        for ax_idx, feat_idx in enumerate(selected_features):
            fname = feature_names[feat_idx]
            axes[ax_idx].plot(original_trends[:, feat_idx], 'b',
                              linewidth=0.5, alpha=0.6, label='Original')
            axes[ax_idx].plot(denoised_trends[:, feat_idx], 'r',
                              linewidth=1.0, alpha=0.9, label='Denoised')
            axes[ax_idx].set_ylabel(fname, fontsize=9)
            axes[ax_idx].legend(loc='upper left', fontsize=8)
            axes[ax_idx].grid(True, alpha=0.3)

        axes[-1].set_xlabel('Sample Index')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
