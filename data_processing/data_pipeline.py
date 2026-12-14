"""
Complete data processing pipeline:
  raw vibration signals -> per-channel feature extraction -> wavelet packet
  threshold denoising -> sliding-window sequences -> DataLoader

Output formats:
  STEP2 per-time dual-channel features: (n_samples, 2, n_features)
  model-side single-channel windows: (n_windows, window_size, n_features)
  model-side dual-channel windows: (n_windows, window_size, 2, n_features)
  multi-segment dual-channel: (n_samples, segment_count, window_size, 2, n_features)
"""

import numpy as np
import pickle
import os
import torch
import torch.utils.data as Data
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .wavelet_denoiser import WaveletPacketDenoiser
from .feature_extractor import extract_all_features, FEATURE_NAMES


DEFAULT_CHANNEL_NAMES = ['horizontal', 'vertical']


class DataPipeline:

    """
    Data processing pipeline managing the full path from raw data to DataLoader.

    Pipeline:
      1. Extract statistical features per sample and per channel from raw
         vibration signals
      2. Horizontal/vertical channels each yield feature degradation trend curves
      3. Denoise every trend curve with wavelet packet thresholding
         (remove spikes while preserving the degradation trend)
      4. Build sequences with a sliding window -> dual-channel shape
         (n_windows, window_size, 2, n_features)
      5. Optional multi-segment rolling input ->
         (n_samples, segment_count, window_size, 2, n_features)
    """

    def __init__(self, window_size=4, stride=1, fs=25600,
                 wavelet='db6', wavelet_level=3, denoising_mode='wavelet',
                 segment_count=1, segment_stride=1):
        """
        Args:
            window_size: sliding window size
            stride: sliding window stride
            fs: sampling frequency
            wavelet: wavelet basis function
            wavelet_level: wavelet packet decomposition level
            segment_count: number of consecutive windows per network input;
                1 keeps the original single-window format
            segment_stride: rolling stride between multi-segment samples
        """
        self.window_size = window_size
        self.stride = stride
        self.segment_count = int(segment_count)
        self.segment_stride = int(segment_stride)
        if self.segment_count < 1:
            raise ValueError("segment_count must be >= 1")
        if self.segment_stride < 1:
            raise ValueError("segment_stride must be >= 1")
        self.fs = fs
        self.denoising_mode = str(denoising_mode or 'wavelet').lower()
        if self.denoising_mode not in {'wavelet', 'causal_wavelet', 'none', 'raw'}:
            raise ValueError(
                "denoising_mode must be 'wavelet', 'causal_wavelet', or 'none'"
            )
        self.denoiser = WaveletPacketDenoiser(
            wavelet=wavelet,
            level=wavelet_level,
        )

    def process_single_bearing(self, bearing_name, bearing_data,
                               channel_names=None):
        """
        Run the full processing flow for one bearing:
        feature extraction -> wavelet packet denoising -> sliding-window sequences

        Args:
            bearing_name: bearing name
            bearing_data: raw data
                single-channel shape (n_samples, signal_length)
                dual-channel shape (n_samples, signal_length, n_channels)
            channel_names: list of channel names

        Returns:
            sequences: window sequences
                single-channel shape (n_windows, window_size, n_features)
                dual-channel shape (n_windows, window_size, n_channels, n_features)
                multi-segment dual-channel shape
                    (n_samples, segment_count, window_size, n_channels, n_features)
            rul_labels: RUL labels, shape (n_windows,)
            feature_names: raw feature names
            raw_features: per-sample features before denoising
            denoised_features: per-sample features after denoising
        """
        n_samples = bearing_data.shape[0]
        is_dual_channel = bearing_data.ndim == 3
        if is_dual_channel:
            n_channels = bearing_data.shape[-1]
            channel_names = self._resolve_channel_names(n_channels, channel_names)
        else:
            n_channels = 1
            channel_names = ['single']

        print(f"\n{'=' * 50}")
        print(f"Processing {bearing_name}: {n_samples} samples")
        print(f"Input shape: {bearing_data.shape}, channels: {channel_names}")
        print(f"{'=' * 50}")

        n_features_per_sample = len(FEATURE_NAMES)

        # Step 1: Extract features per channel; never concatenate raw signals.
        print("Step 1: Extracting channel-wise features from raw signals...")
        if is_dual_channel:
            raw_features = np.zeros(
                (n_samples, n_channels, n_features_per_sample), dtype=np.float32
            )
            for ch_idx, ch_name in enumerate(channel_names):
                desc = f"Feature extraction {bearing_name}/{ch_name}"
                for i in tqdm(range(n_samples), desc=desc):
                    raw_features[i, ch_idx] = extract_all_features(
                        bearing_data[i, :, ch_idx], fs=self.fs
                    )
        else:
            raw_features = np.zeros((n_samples, n_features_per_sample),
                                    dtype=np.float32)
            for i in tqdm(range(n_samples),
                          desc=f"Feature extraction {bearing_name}"):
                raw_features[i] = extract_all_features(bearing_data[i],
                                                       fs=self.fs)

        # Step 2: Wavelet packet threshold denoising
        print("Step 2: Wavelet packet denoising feature trends...")
        if self.denoising_mode in {'none', 'raw'}:
            print("Step 2 override: keeping raw feature trends (causal mode)...")
            denoised_features = raw_features.copy()
        elif self.denoising_mode == 'causal_wavelet':
            print("Step 2: prefix-only wavelet packet denoising...")
            if is_dual_channel:
                denoised_features = np.zeros_like(raw_features)
                for ch_idx, ch_name in enumerate(channel_names):
                    denoised_features[:, ch_idx, :] = \
                        self.denoiser.denoise_feature_trends_causal(
                            raw_features[:, ch_idx, :],
                            feature_names=FEATURE_NAMES,
                            bearing_name=f'{bearing_name}/{ch_name}',
                        )
            else:
                denoised_features = self.denoiser.denoise_feature_trends_causal(
                    raw_features, feature_names=FEATURE_NAMES,
                    bearing_name=bearing_name,
                )
        elif is_dual_channel:
            denoised_features = np.zeros_like(raw_features)
            for ch_idx, ch_name in enumerate(channel_names):
                denoised_features[:, ch_idx, :] = \
                    self.denoiser.denoise_feature_trends(
                        raw_features[:, ch_idx, :],
                        feature_names=FEATURE_NAMES,
                        bearing_name=f'{bearing_name}/{ch_name}',
                    )
        else:
            denoised_features = self.denoiser.denoise_feature_trends(
                raw_features, feature_names=FEATURE_NAMES, bearing_name=bearing_name
            )

        # Step 3: Build sequences with a sliding window
        if self.window_size == 1:
            print("Step 3: Keeping one feature record per physical time point...")
        else:
            print(f"Step 3: Creating sequences (window={self.window_size}, "
                  f"stride={self.stride})...")
        sequences, rul_labels = self._create_sequences(denoised_features, n_samples)
        if self.window_size == 1:
            sequences = np.squeeze(sequences, axis=1)
        if self.segment_count > 1:
            print(f"Step 4: Creating rolling multi-segment samples "
                  f"(segments={self.segment_count}, segment_stride={self.segment_stride})...")
            sequences, rul_labels = self._create_multi_segment_sequences(
                sequences, rul_labels
            )

        feature_names = list(FEATURE_NAMES)

        print(f"Result: sequences shape = {sequences.shape}, labels shape = {rul_labels.shape}")
        return sequences, rul_labels, feature_names, raw_features, denoised_features

    @staticmethod
    def _resolve_channel_names(n_channels, channel_names=None):
        if channel_names is None:
            channel_names = DEFAULT_CHANNEL_NAMES[:n_channels]
        channel_names = [str(name) for name in channel_names]
        if len(channel_names) < n_channels:
            channel_names.extend([
                f'channel_{idx + 1}' for idx in range(len(channel_names), n_channels)
            ])
        return channel_names[:n_channels]

    def _create_sequences(self, per_sample_features, total_samples):
        """
        Build sequences with a sliding window, preserving the time-step structure.

        Args:
            per_sample_features:
                single-channel shape (n_samples, n_features)
                dual-channel shape (n_samples, n_channels, n_features)
            total_samples: total number of raw samples

        Returns:
            sequences:
                single-channel shape (n_windows, window_size, n_features)
                dual-channel shape (n_windows, window_size, n_channels, n_features)
            rul_labels: shape (n_windows,)
        """
        n_windows = (per_sample_features.shape[0] - self.window_size) // self.stride + 1
        feature_shape = per_sample_features.shape[1:]
        sequences = np.zeros((n_windows, self.window_size, *feature_shape),
                             dtype=np.float32)
        rul_labels = np.zeros(n_windows, dtype=np.float32)

        for i in range(n_windows):
            start = i * self.stride
            end = start + self.window_size
            sequences[i] = per_sample_features[start:end]

            # RUL: normalize the window endpoint position to [0, 1].
            # Normalize the usable window sequence itself from 1 to 0.  The
            # former raw-endpoint formula made the first target depend on the
            # bearing length and severely truncated short-bearing targets.
            rul_labels[i] = (
                1.0
                if n_windows <= 1
                else 1.0 - i / float(n_windows - 1)
            )

        return sequences, rul_labels

    @staticmethod
    def create_windows_from_points(
        point_features, point_labels, window_size=10, stride=1
    ):
        """Create model windows after point-level normalization.

        ``point_features`` contains every physical acquisition exactly once.
        Labels are attached to the endpoint of each window; experiment-level
        label modes may subsequently renormalize the usable windows to 1..0.
        """

        point_features = np.asarray(point_features, dtype=np.float32)
        point_labels = np.asarray(point_labels, dtype=np.float32).reshape(-1)
        window_size = int(window_size)
        stride = int(stride)
        if point_features.ndim not in (2, 3):
            raise ValueError(
                "Point features must be [time, features] or "
                f"[time, channels, features], got {point_features.shape}"
            )
        if len(point_features) != len(point_labels):
            raise ValueError("Point features and labels must align")
        if window_size < 1 or stride < 1:
            raise ValueError("window_size and stride must be positive")
        if len(point_features) < window_size:
            raise ValueError(
                f"Need at least {window_size} points to create a window, "
                f"got {len(point_features)}"
            )

        starts = range(0, len(point_features) - window_size + 1, stride)
        starts = list(starts)
        windows = np.empty(
            (len(starts), window_size, *point_features.shape[1:]),
            dtype=np.float32,
        )
        labels = np.empty(len(starts), dtype=np.float32)
        for index, start in enumerate(starts):
            end = start + window_size
            windows[index] = point_features[start:end]
            labels[index] = point_labels[end - 1]
        return windows, labels

    def _create_multi_segment_sequences(self, sequences, labels):
        """
        Group consecutive sliding windows into one network sample.

        For example, with segment_count=3:
            sample_0 = [window_0, window_1, window_2] -> label_2
            sample_1 = [window_1, window_2, window_3] -> label_3
        """
        return DataPipeline.create_multi_segment_sequences(
            sequences, labels, self.segment_count, self.segment_stride
        )

    @staticmethod
    def create_multi_segment_sequences(sequences, labels, segment_count=3,
                                       segment_stride=1):
        """Create multi-segment rolling input samples; the label is the RUL
        at the endpoint of the last window segment."""
        segment_count = int(segment_count)
        segment_stride = int(segment_stride)
        if segment_count < 1:
            raise ValueError("segment_count must be >= 1")
        if segment_stride < 1:
            raise ValueError("segment_stride must be >= 1")
        if segment_count == 1:
            return sequences, labels
        if sequences.shape[0] < segment_count:
            raise ValueError(
                f"Need at least {segment_count} windows to build multi-segment "
                f"samples, got {sequences.shape[0]}"
            )

        n_samples = (sequences.shape[0] - segment_count) // segment_stride + 1
        segment_shape = sequences.shape[1:]
        multi_sequences = np.zeros(
            (n_samples, segment_count, *segment_shape), dtype=np.float32
        )
        multi_labels = np.zeros(n_samples, dtype=np.float32)

        for i in range(n_samples):
            start = i * segment_stride
            end = start + segment_count
            multi_sequences[i] = sequences[start:end]
            multi_labels[i] = labels[end - 1]

        return multi_sequences, multi_labels

    def process_all_bearings(self, data_npz_path,
                             output_dir='outputs/xjtu_sy/bearing_features',
                             plot_dir='outputs/xjtu_sy/denoised_plots'):
        """
        Process and save the data of all bearings.

        Args:
            data_npz_path: path of the raw archive npz file
            output_dir: directory for saving features
            plot_dir: directory for saving denoising plots

        Returns:
            all_features: dict {bearing_name: (features, rul_labels, feature_names)}
        """
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(plot_dir, exist_ok=True)

        data = np.load(data_npz_path, allow_pickle=True)
        bearing_names = sorted([k.replace('data_', '') for k in data.files
                                if k.startswith('data_')])
        channel_names = None
        if 'channel_names' in data.files:
            channel_names = [str(x) for x in data['channel_names'].tolist()]

        print(f"Found {len(bearing_names)} bearings: {bearing_names}")

        all_features = {}
        for bearing_name in bearing_names:
            data_key = f'data_{bearing_name}'
            bearing_data = data[data_key]

            features, rul_labels, feature_names, raw_features, denoised_features = \
                self.process_single_bearing(
                    bearing_name, bearing_data, channel_names=channel_names
                )

            metadata = {
                'input_format': self._infer_input_format(features),
                'channel_names': self._resolve_channel_names(
                    self._channel_axis_size(features), channel_names
                ) if self._is_dual_channel_feature_array(features) else ['single'],
                'window_size': self.window_size,
                'stride': self.stride,
                'segment_count': self.segment_count,
                'segment_stride': self.segment_stride,
                'denoising_mode': (
                    'none' if self.denoising_mode == 'raw'
                    else self.denoising_mode
                ),
            }

            # Save features
            save_path = os.path.join(output_dir, f'{bearing_name}_features.pkl')
            self.save_bearing_features(features, rul_labels, feature_names,
                                       save_path, metadata=metadata)

            # Generate denoising comparison plots
            if self._is_dual_channel_feature_array(features):
                for ch_idx, ch_name in enumerate(metadata['channel_names']):
                    trend_plot_path = os.path.join(
                        plot_dir,
                        f'{bearing_name}_{ch_name}_feature_trend_comparison.png'
                    )
                    self.denoiser.plot_trend_denoise_comparison(
                        raw_features[:, ch_idx, :],
                        denoised_features[:, ch_idx, :],
                        FEATURE_NAMES,
                        save_path=trend_plot_path,
                        title=f'{bearing_name}/{ch_name}',
                    )
            else:
                trend_plot_path = os.path.join(
                    plot_dir, f'{bearing_name}_feature_trend_comparison.png')
                self.denoiser.plot_trend_denoise_comparison(
                    raw_features, denoised_features, FEATURE_NAMES,
                    save_path=trend_plot_path, title=bearing_name
                )

            all_features[bearing_name] = (features, rul_labels, feature_names)

        print(f"\nAll bearings processed! Features saved to: {output_dir}")
        return all_features

    @staticmethod
    def _is_dual_channel_feature_array(features):
        return features.ndim in (3, 4, 5) and features.shape[-2] == 2

    @staticmethod
    def _channel_axis_size(features):
        if features.ndim == 3:
            return features.shape[1]
        if features.ndim == 4:
            return features.shape[2]
        if features.ndim == 5:
            return features.shape[3]
        raise ValueError(f"Unsupported feature shape: {features.shape}")

    @staticmethod
    def _infer_input_format(features):
        if features.ndim == 3 and features.shape[-2] == 2:
            return 'point_dual_channel'
        if features.ndim == 3:
            return 'single_channel'
        if features.ndim == 4:
            return 'dual_channel'
        if features.ndim == 5:
            return 'multi_segment_dual_channel'
        return f'unknown_{features.ndim}d'

    @staticmethod
    def save_bearing_features(features, rul_labels, feature_names, save_path,
                              metadata=None):
        """Save the feature data of a single bearing."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        payload = {
            'features': features,
            'rul_labels': rul_labels,
            'feature_names': feature_names,
        }
        if metadata:
            payload.update(metadata)
        with open(save_path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"  Features saved: {save_path}")

    @staticmethod
    def load_bearing_feature_record(load_path):
        """Load the complete feature record of a single bearing."""
        with open(load_path, 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def load_bearing_features(load_path):
        """Load the feature data of a single bearing."""
        data = DataPipeline.load_bearing_feature_record(load_path)
        return data['features'], data['rul_labels'], data['feature_names']

    @staticmethod
    def normalize_feature_array(features):
        """
        Standardize a feature array with StandardScaler.

        Single channel: apply StandardScaler to the last feature dimension.
        Dual channel: one independent StandardScaler per channel so that
        horizontal/vertical channel statistics do not pollute each other.
        Multi-segment dual channel: keep the segment structure and use one
        independent StandardScaler per channel.
        """
        if features.ndim == 3:
            n, seq_len, n_feat = features.shape
            scaler = StandardScaler()
            normalized = scaler.fit_transform(
                features.reshape(-1, n_feat)
            ).reshape(n, seq_len, n_feat)
            return normalized.astype(np.float32), scaler

        if features.ndim == 4:
            n, seq_len, n_channels, n_feat = features.shape
            normalized = np.zeros_like(features, dtype=np.float32)
            scalers = []
            for ch_idx in range(n_channels):
                scaler = StandardScaler()
                channel_features = features[:, :, ch_idx, :].reshape(-1, n_feat)
                normalized[:, :, ch_idx, :] = scaler.fit_transform(
                    channel_features
                ).reshape(n, seq_len, n_feat)
                scalers.append(scaler)
            return normalized, scalers

        if features.ndim == 5:
            n, segment_count, seq_len, n_channels, n_feat = features.shape
            normalized = np.zeros_like(features, dtype=np.float32)
            scalers = []
            for ch_idx in range(n_channels):
                scaler = StandardScaler()
                channel_features = features[:, :, :, ch_idx, :].reshape(-1, n_feat)
                normalized[:, :, :, ch_idx, :] = scaler.fit_transform(
                    channel_features
                ).reshape(n, segment_count, seq_len, n_feat)
                scalers.append(scaler)
            return normalized, scalers

        raise ValueError(f"Unsupported feature shape: {features.shape}")

    @staticmethod
    def normalize_point_feature_array(features):
        """Standardize unique physical time points before window creation.

        A dual-channel array is fitted independently per channel so horizontal
        and vertical feature statistics cannot contaminate one another.
        """

        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 2:
            scaler = StandardScaler()
            normalized = scaler.fit_transform(features)
            return normalized.astype(np.float32), scaler
        if features.ndim == 3:
            n_points, n_channels, n_features = features.shape
            normalized = np.zeros_like(features, dtype=np.float32)
            scalers = []
            for channel_index in range(n_channels):
                scaler = StandardScaler()
                normalized[:, channel_index, :] = scaler.fit_transform(
                    features[:, channel_index, :].reshape(n_points, n_features)
                )
                scalers.append(scaler)
            return normalized, scalers
        raise ValueError(
            "Point features must be [time, features] or "
            f"[time, channels, features], got {features.shape}"
        )

    @staticmethod
    def normalize_feature_array_online_expanding(features, epsilon=1e-8):
        """Standardize each time point with statistics from its causal prefix."""
        features = np.asarray(features, dtype=np.float64)
        if features.ndim < 2:
            raise ValueError("features must have a time axis and at least one feature axis")
        flat = features.reshape(features.shape[0], -1)
        normalized = np.zeros_like(flat)
        mean = np.zeros(flat.shape[1], dtype=np.float64)
        squared_deviation = np.zeros_like(mean)
        for index, value in enumerate(flat, start=1):
            delta = value - mean
            mean += delta / index
            squared_deviation += delta * (value - mean)
            variance = squared_deviation / index
            scale = np.sqrt(np.maximum(variance, 0.0))
            normalized[index - 1] = np.divide(
                value - mean,
                scale,
                out=np.zeros_like(value),
                where=scale > float(epsilon),
            )
        return normalized.reshape(features.shape).astype(np.float32), None

    @staticmethod
    def normalize_point_feature_array_causal_prefix(features, prefix_count=5):
        """Causal-prefix counterpart of point-level channel normalization."""

        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 2:
            channel_view = features[:, None, :]
            squeeze_channel = True
        elif features.ndim == 3:
            channel_view = features
            squeeze_channel = False
        else:
            raise ValueError(
                "Point features must be [time, features] or "
                f"[time, channels, features], got {features.shape}"
            )

        n_points, n_channels, n_features = channel_view.shape
        prefix_count = max(1, min(int(prefix_count), n_points))
        normalized = np.zeros_like(channel_view, dtype=np.float32)
        frozen_scalers = []
        for channel_index in range(n_channels):
            channel = channel_view[:, channel_index, :]
            for point_index in range(prefix_count):
                online_scaler = StandardScaler()
                online_scaler.fit(channel[: point_index + 1])
                normalized[point_index, channel_index] = online_scaler.transform(
                    channel[point_index : point_index + 1]
                )[0]
            frozen_scaler = StandardScaler()
            frozen_scaler.fit(channel[:prefix_count])
            if prefix_count < n_points:
                normalized[prefix_count:, channel_index] = frozen_scaler.transform(
                    channel[prefix_count:]
                )
            frozen_scalers.append(frozen_scaler)

        if squeeze_channel:
            return normalized[:, 0], frozen_scalers[0]
        return normalized, frozen_scalers

    @staticmethod
    def normalize_feature_array_causal_prefix(features, prefix_count=5):
        """Normalize one bearing without looking beyond the current sample.

        Before ``prefix_count`` samples have arrived, sample ``t`` is
        transformed with statistics fitted on samples ``[0, t]``.  Once the
        calibration prefix is complete, its statistics are frozen and used
        for every later sample.  Channels are calibrated independently, as in
        :meth:`normalize_feature_array`.

        This is intentionally different from per-bearing normalization, which
        fits on the complete run-to-failure test trajectory and therefore
        leaks future distribution information into early predictions.
        """

        features = np.asarray(features, dtype=np.float32)
        if features.ndim not in (3, 4, 5):
            raise ValueError(f"Unsupported feature shape: {features.shape}")
        if features.shape[0] < 1:
            raise ValueError("features must contain at least one sample")
        prefix_count = max(1, min(int(prefix_count), features.shape[0]))

        if features.ndim == 3:
            channel_axis = None
            n_channels = 1
        elif features.ndim == 4:
            channel_axis = 2
            n_channels = features.shape[2]
        else:
            channel_axis = 3
            n_channels = features.shape[3]

        normalized = np.zeros_like(features, dtype=np.float32)
        frozen_scalers = []
        for channel_index in range(n_channels):
            if channel_axis is None:
                channel = features
                target = normalized
            else:
                channel = np.take(features, channel_index, axis=channel_axis)
                target = np.take(normalized, channel_index, axis=channel_axis)
            n_features = channel.shape[-1]

            for sample_index in range(prefix_count):
                online_scaler = StandardScaler()
                observed = channel[: sample_index + 1].reshape(-1, n_features)
                online_scaler.fit(observed)
                target[sample_index] = online_scaler.transform(
                    channel[sample_index].reshape(-1, n_features)
                ).reshape(channel[sample_index].shape)

            frozen_scaler = StandardScaler()
            frozen_scaler.fit(channel[:prefix_count].reshape(-1, n_features))
            if prefix_count < features.shape[0]:
                target[prefix_count:] = frozen_scaler.transform(
                    channel[prefix_count:].reshape(-1, n_features)
                ).reshape(channel[prefix_count:].shape)

            if channel_axis is not None:
                index = [slice(None)] * features.ndim
                index[channel_axis] = channel_index
                normalized[tuple(index)] = target
            frozen_scalers.append(frozen_scaler)

        scaler_output = frozen_scalers[0] if channel_axis is None else frozen_scalers
        return normalized.astype(np.float32), scaler_output

    NORMALIZATION_STATE_FILENAME = "normalization_state.npz"

    @staticmethod
    def _filesystem_path(path):
        absolute = os.path.abspath(os.fspath(path))
        if (
            os.name == "nt"
            and len(absolute) >= 240
            and not absolute.startswith("\\\\?\\")
        ):
            return "\\\\?\\" + absolute
        return absolute

    @staticmethod
    def normalization_state_path(checkpoint_path):
        """Return the numeric scaler sidecar associated with a checkpoint."""
        return os.path.join(
            os.path.dirname(os.path.abspath(os.fspath(checkpoint_path))),
            DataPipeline.NORMALIZATION_STATE_FILENAME,
        )

    @staticmethod
    def save_normalization_state(scaler, checkpoint_path):
        """Save a fitted single/dual-channel StandardScaler without pickle.

        The sidecar contains numeric arrays only and is written atomically next
        to its model checkpoint.  Loading restores one StandardScaler for a
        single-channel input or a list of two for dual-channel inputs.
        """
        channel_separate = not isinstance(scaler, StandardScaler)
        scalers = list(scaler) if channel_separate else [scaler]
        if (channel_separate and len(scalers) != 2) or (
            not channel_separate and len(scalers) != 1
        ) or not all(isinstance(item, StandardScaler) for item in scalers):
            raise ValueError(
                "Normalization state must be one StandardScaler or a list of two"
            )
        means, scales, feature_counts = [], [], []
        for item in scalers:
            mean = np.asarray(item.mean_, dtype=np.float64)
            scale = np.asarray(item.scale_, dtype=np.float64)
            if mean.ndim != 1 or scale.shape != mean.shape or mean.size == 0:
                raise ValueError("Invalid StandardScaler mean_/scale_ shape")
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
                raise ValueError("Normalization state must be finite")
            if np.any(scale <= 0.0):
                raise ValueError("StandardScaler scale_ must be positive")
            if int(item.n_features_in_) != mean.size:
                raise ValueError("StandardScaler n_features_in_ does not match mean_")
            means.append(mean)
            scales.append(scale)
            feature_counts.append(int(item.n_features_in_))
        if len(set(feature_counts)) != 1:
            raise ValueError("All channel scalers must use the same feature count")

        path = DataPipeline.normalization_state_path(checkpoint_path)
        filesystem_path = DataPipeline._filesystem_path(path)
        temporary_path = filesystem_path + ".tmp"
        with open(temporary_path, "wb") as stream:
            np.savez_compressed(
                stream,
                format_version=np.asarray(1, dtype=np.int64),
                n_channels=np.asarray(len(scalers), dtype=np.int64),
                mean_=np.stack(means),
                scale_=np.stack(scales),
                n_features_in_=np.asarray(feature_counts, dtype=np.int64),
            )
        os.replace(temporary_path, filesystem_path)
        return path

    @staticmethod
    def load_normalization_state(checkpoint_path):
        """Load the numeric scaler sidecar with pickle explicitly disabled."""
        path = DataPipeline.normalization_state_path(checkpoint_path)
        filesystem_path = DataPipeline._filesystem_path(path)
        with np.load(filesystem_path, allow_pickle=False) as archive:
            required = {
                "format_version", "n_channels", "mean_", "scale_",
                "n_features_in_",
            }
            if not required.issubset(archive.files):
                raise ValueError(f"Incomplete normalization state: {path}")
            if int(archive["format_version"].reshape(-1)[0]) != 1:
                raise ValueError(f"Unsupported normalization state version: {path}")
            n_channels = int(archive["n_channels"].reshape(-1)[0])
            means = np.asarray(archive["mean_"], dtype=np.float64)
            scales = np.asarray(archive["scale_"], dtype=np.float64)
            feature_counts = np.asarray(archive["n_features_in_"], dtype=np.int64)
        if n_channels not in (1, 2):
            raise ValueError("Normalization state must contain one or two channels")
        if feature_counts.shape != (n_channels,) or np.any(feature_counts <= 0):
            raise ValueError("Invalid normalization state feature counts")
        if means.shape != scales.shape or means.shape != (
            n_channels, int(feature_counts[0])
        ):
            raise ValueError("Normalization state array shapes are inconsistent")
        if np.any(feature_counts != feature_counts[0]):
            raise ValueError("All channel scalers must use the same feature count")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(scales)):
            raise ValueError("Normalization state must be finite")
        if np.any(scales <= 0.0):
            raise ValueError("StandardScaler scale_ must be positive")

        scalers = []
        for channel_index in range(n_channels):
            item = StandardScaler()
            item.mean_ = means[channel_index].copy()
            item.scale_ = scales[channel_index].copy()
            item.var_ = np.square(item.scale_)
            item.n_features_in_ = int(feature_counts[channel_index])
            scalers.append(item)
        return scalers[0] if n_channels == 1 else scalers

    @staticmethod
    def transform_feature_array(features, scaler):
        """Apply already-fitted training scalers without refitting on new data."""

        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 3:
            n_samples, sequence_length, n_features = features.shape
            return scaler.transform(features.reshape(-1, n_features)).reshape(
                n_samples, sequence_length, n_features
            ).astype(np.float32)

        if features.ndim == 4:
            n_samples, sequence_length, n_channels, n_features = features.shape
            if len(scaler) != n_channels:
                raise ValueError("Scaler count does not match feature channels")
            transformed = np.zeros_like(features, dtype=np.float32)
            for channel_index, channel_scaler in enumerate(scaler):
                channel = features[:, :, channel_index, :].reshape(-1, n_features)
                transformed[:, :, channel_index, :] = channel_scaler.transform(
                    channel
                ).reshape(n_samples, sequence_length, n_features)
            return transformed

        if features.ndim == 5:
            (
                n_samples,
                segment_count,
                sequence_length,
                n_channels,
                n_features,
            ) = features.shape
            if len(scaler) != n_channels:
                raise ValueError("Scaler count does not match feature channels")
            transformed = np.zeros_like(features, dtype=np.float32)
            for channel_index, channel_scaler in enumerate(scaler):
                channel = features[:, :, :, channel_index, :].reshape(
                    -1, n_features
                )
                transformed[:, :, :, channel_index, :] = channel_scaler.transform(
                    channel
                ).reshape(
                    n_samples, segment_count, sequence_length, n_features
                )
            return transformed

        raise ValueError(f"Unsupported feature shape: {features.shape}")

    @staticmethod
    def normalize_joint_feature_arrays(feature_arrays):
        """
        Concatenate several feature arrays along the sample axis and apply a
        single StandardScaler.fit_transform.

        The results are split back into a list matching the input sample
        counts. This function does not use labels.
        """
        if not feature_arrays:
            raise ValueError("feature_arrays must not be empty")
        ndim = feature_arrays[0].ndim
        trailing_shape = feature_arrays[0].shape[1:]
        for arr in feature_arrays:
            if arr.ndim != ndim or arr.shape[1:] != trailing_shape:
                raise ValueError(
                    "All feature arrays must share ndim and non-sample shape: "
                    f"expected (*, {trailing_shape}), got {arr.shape}"
                )

        sizes = [arr.shape[0] for arr in feature_arrays]
        combined = np.vstack(feature_arrays)
        normalized, scaler = DataPipeline.normalize_feature_array(combined)

        normalized_arrays = []
        start = 0
        for size in sizes:
            end = start + size
            normalized_arrays.append(normalized[start:end])
            start = end

        return normalized_arrays, scaler

    @staticmethod
    def _normalize_train_test_features(train_features, test_features):
        """Global train/test standardization, compatible with single- and
        dual-channel inputs."""
        if train_features.ndim == 3:
            n_train, seq_len, n_feat = train_features.shape
            n_test = test_features.shape[0]
            scaler = StandardScaler()
            X_train = scaler.fit_transform(
                train_features.reshape(-1, n_feat)
            ).reshape(n_train, seq_len, n_feat)
            X_test = scaler.transform(
                test_features.reshape(-1, n_feat)
            ).reshape(n_test, seq_len, n_feat)
            return X_train.astype(np.float32), X_test.astype(np.float32), scaler

        if train_features.ndim == 4:
            n_train, seq_len, n_channels, n_feat = train_features.shape
            n_test = test_features.shape[0]
            X_train = np.zeros_like(train_features, dtype=np.float32)
            X_test = np.zeros_like(test_features, dtype=np.float32)
            scalers = []
            for ch_idx in range(n_channels):
                scaler = StandardScaler()
                train_ch = train_features[:, :, ch_idx, :].reshape(-1, n_feat)
                test_ch = test_features[:, :, ch_idx, :].reshape(-1, n_feat)
                X_train[:, :, ch_idx, :] = scaler.fit_transform(train_ch).reshape(
                    n_train, seq_len, n_feat
                )
                X_test[:, :, ch_idx, :] = scaler.transform(test_ch).reshape(
                    n_test, seq_len, n_feat
                )
                scalers.append(scaler)
            return X_train, X_test, scalers

        if train_features.ndim == 5:
            n_train, segment_count, seq_len, n_channels, n_feat = train_features.shape
            n_test = test_features.shape[0]
            X_train = np.zeros_like(train_features, dtype=np.float32)
            X_test = np.zeros_like(test_features, dtype=np.float32)
            scalers = []
            for ch_idx in range(n_channels):
                scaler = StandardScaler()
                train_ch = train_features[:, :, :, ch_idx, :].reshape(-1, n_feat)
                test_ch = test_features[:, :, :, ch_idx, :].reshape(-1, n_feat)
                X_train[:, :, :, ch_idx, :] = scaler.fit_transform(train_ch).reshape(
                    n_train, segment_count, seq_len, n_feat
                )
                X_test[:, :, :, ch_idx, :] = scaler.transform(test_ch).reshape(
                    n_test, segment_count, seq_len, n_feat
                )
                scalers.append(scaler)
            return X_train, X_test, scalers

        raise ValueError(f"Unsupported feature shape: {train_features.shape}")

    @staticmethod
    def create_dataloaders(train_features, train_labels, test_features, test_labels,
                           batch_size=16, workers=0, normalize=True,
                           sample_weights=None, sampling_generator=None,
                           train_extra=None):
        """Create the training and evaluation PyTorch DataLoaders.

        Args:
            train_features: shape (n_train, seq_len, n_features)
            train_labels: shape (n_train,)
            test_features: shape (n_test, seq_len, n_features)
            test_labels: shape (n_test,)
            batch_size: training batch size
            workers: DataLoader worker processes
            normalize: whether to apply a global StandardScaler
            sample_weights: optional training sample weights for
                WeightedRandomSampler

        Returns:
            train_loader, test_loader, scaler
        """
        if normalize:
            X_train, X_test, scaler = DataPipeline._normalize_train_test_features(
                train_features, test_features
            )
        else:
            scaler = None
            X_train = train_features
            X_test = test_features

        train_set = torch.tensor(X_train).float()
        test_set = torch.tensor(X_test).float()
        train_label = torch.tensor(train_labels).float().unsqueeze(1)
        test_label = torch.tensor(test_labels).float().unsqueeze(1)

        train_dataset = Data.TensorDataset(train_set, train_label)
        if train_extra is not None:
            train_extra = torch.as_tensor(train_extra, dtype=torch.float32)
            if train_extra.ndim == 1:
                train_extra = train_extra.unsqueeze(1)
            if len(train_extra) != len(train_set):
                raise ValueError("train_extra must align with train_features")
            train_dataset = Data.TensorDataset(
                train_set, train_label, train_extra
            )
        # A dedicated generator keeps sample order independent from random
        # numbers consumed while constructing model branches.
        if sample_weights is not None:
            sample_weights = torch.as_tensor(sample_weights, dtype=torch.double)
            sampler = Data.WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
                generator=sampling_generator,
            )
            shuffle = False
        else:
            sampler = None
            shuffle = True

        train_loader = Data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            num_workers=workers,
            drop_last=True,
            shuffle=shuffle,
            sampler=sampler,
            generator=sampling_generator,
        )
        test_loader = Data.DataLoader(
            dataset=Data.TensorDataset(test_set, test_label),
            batch_size=batch_size,
            num_workers=workers,
            drop_last=False,
        )

        return train_loader, test_loader, scaler
