import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy import signal as sig


def compute_music_spectrum(array_signal, num_antennas, num_doa=1):
    """Compute MUSIC spatial spectrum for DOA estimation."""
    R = np.dot(array_signal, array_signal.conj().T) / array_signal.shape[1]

    eigenvalues, eigenvectors = np.linalg.eig(R)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    Un = eigenvectors[:, num_doa:]

    theta_range = np.linspace(-90, 90, 181)
    spectrum = np.zeros(len(theta_range))

    for i, theta in enumerate(theta_range):
        theta_rad = theta * np.pi / 180
        a = np.exp(1j * np.pi * np.arange(num_antennas) * np.sin(theta_rad)).reshape(-1, 1)
        spectrum[i] = 1 / np.abs(a.conj().T @ Un @ Un.conj().T @ a)

    spectrum = spectrum / (np.max(spectrum) + 1e-12)
    return spectrum


def compute_mvdr_beamforming(array_signal, num_antennas, num_angles=61):
    """Compute MVDR beamforming output."""
    R = np.dot(array_signal, array_signal.conj().T) / array_signal.shape[1]
    R_inv = np.linalg.inv(R + 1e-6 * np.eye(num_antennas))

    theta_range = np.linspace(-90, 90, num_angles)
    beamforming_output = np.zeros(num_angles)

    for i, theta in enumerate(theta_range):
        theta_rad = theta * np.pi / 180
        a = np.exp(1j * np.pi * np.arange(num_antennas) * np.sin(theta_rad)).reshape(-1, 1)
        beamforming_output[i] = np.abs(a.conj().T @ R_inv @ a) / (np.trace(a.conj().T @ R_inv @ a) + 1e-12)

    beamforming_output = beamforming_output / (np.max(beamforming_output) + 1e-12)
    return beamforming_output


def compute_time_delay_features(array_signal, num_antennas):
    """Compute time delay features using cross-correlation."""
    ref_antenna = array_signal[0]
    time_delay_features = []

    for i in range(1, num_antennas):
        correlation = np.correlate(np.abs(ref_antenna), np.abs(array_signal[i]), mode="full")
        lag = np.argmax(correlation) - (len(ref_antenna) - 1)
        time_delay_features.append(lag)

    time_delay_features = np.array(time_delay_features)
    norm = np.linalg.norm(time_delay_features) + 1e-8
    return time_delay_features / norm


def extract_traditional_features(signals, num_antennas):
    """Extract traditional signal processing features."""
    features = []

    for i in range(signals.shape[0]):
        array_signal = signals[i]

        music_spec = compute_music_spectrum(array_signal, num_antennas)
        mvdr_output = compute_mvdr_beamforming(array_signal, num_antennas)
        time_delays = compute_time_delay_features(array_signal, num_antennas)

        feature_vector = np.concatenate(
            [music_spec.reshape(-1), mvdr_output.reshape(-1), time_delays.reshape(-1)]
        )
        features.append(feature_vector)

    return np.array(features)


class ArraySignalDataset(Dataset):
    def __init__(self, signals, positions, augment=False):
        self.signals = signals
        self.positions = positions
        self.augment = augment

    def __len__(self):
        return len(self.signals)

    def _augment_signal(self, signal):
        """
        Data augmentation that keeps distance cues mostly intact.

        Avoid random global amplitude scaling here, otherwise range-related
        power information gets weakened.
        """
        if np.random.random() > 0.5:
            phase_shift = np.random.uniform(-np.pi, np.pi)
            signal = signal * np.exp(1j * phase_shift)

        if np.random.random() > 0.5:
            noise_level = np.random.uniform(0.002, 0.01)
            noise = noise_level * (
                np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
            )
            signal = signal + noise

        if np.random.random() > 0.5:
            shift = np.random.randint(-3, 4)
            signal = np.roll(signal, shift, axis=-1)

        return signal

    def __getitem__(self, idx):
        signal = self.signals[idx].copy()

        if self.augment:
            signal = self._augment_signal(signal)

        signal_real = np.real(signal)
        signal_imag = np.imag(signal)
        signal_tensor = torch.tensor(np.stack([signal_real, signal_imag], axis=0), dtype=torch.float32)

        position_tensor = torch.tensor(self.positions[idx], dtype=torch.float32)
        return signal_tensor, position_tensor


def normalize_signals(signals):
    """
    Global normalization (single scale for whole dataset).

    This keeps relative amplitude differences across samples, which are
    informative for 3D range estimation.
    """
    global_scale = np.percentile(np.abs(signals), 99.5)
    global_scale = float(max(global_scale, 1e-8))
    signals_normalized = signals / global_scale
    norm_params = {"signal_scale": global_scale}
    return signals_normalized, norm_params


def preprocess_data(signals, positions, normalize=True):
    norm_params = {}

    if normalize:
        signals_normalized, sig_norm = normalize_signals(signals)
        norm_params.update(sig_norm)

        pos_mean = np.mean(positions, axis=0)
        pos_std = np.std(positions, axis=0)
        positions_normalized = (positions - pos_mean) / (pos_std + 1e-8)
        norm_params.update({"pos_mean": pos_mean, "pos_std": pos_std})

        return signals_normalized, positions_normalized, norm_params

    return signals, positions, None


def inverse_normalize(positions_normalized, norm_params):
    return positions_normalized * norm_params["pos_std"] + norm_params["pos_mean"]


def create_dataloaders(
    signals,
    positions,
    batch_size=32,
    test_size=0.2,
    val_size=0.1,
    normalize=True,
    augment_train=False,
):
    signals_processed, positions_processed, norm_params = preprocess_data(signals, positions, normalize)

    X_train, X_temp, y_train, y_temp = train_test_split(
        signals_processed,
        positions_processed,
        test_size=test_size + val_size,
        random_state=42,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_size / (test_size + val_size),
        random_state=42,
    )

    train_dataset = ArraySignalDataset(X_train, y_train, augment=augment_train)
    val_dataset = ArraySignalDataset(X_val, y_val, augment=False)
    test_dataset = ArraySignalDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader, norm_params
