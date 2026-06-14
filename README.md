# Array Signal Localization

Deep learning based 3D target localization using array signal processing (URA/ULA).

## Overview

This project simulates array radar/signal received from low-altitude targets and uses neural networks to estimate their 3D positions (x, y, z). It supports both Uniform Linear Arrays (ULA) and Uniform Rectangular Arrays (URA), with configurable multipath effects and path loss models.

### Key Features

- **Signal Simulation**: ULA/URA array signal generation with multipath and noise
- **Deep Learning Models**: CNN, ResNet (with SE attention), and UNet architectures
- **End-to-End Pipeline**: Data generation → preprocessing → training → evaluation
- **Rich Visualization**: 3D position maps, error distributions, error-vs-distance plots
- **Traditional Methods**: MUSIC spectrum and MVDR beamforming feature extraction (for comparison)

## Project Structure

```
├── signal_generator.py    # Array signal generation (URA/ULA, multipath, path loss)
├── model.py               # Neural network architectures (CNN, ResNet, UNet)
├── dataset.py             # Dataset construction, preprocessing, feature extraction
├── train.py               # Training pipeline with early stopping & checkpointing
├── evaluate.py            # Evaluation metrics and visualization
├── main.py                # Main entry: full train + evaluate pipeline
├── plot_results.py        # Re-plot results from a saved checkpoint
├── test_simple.py         # Quick test script for development
├── requirements.txt       # Python dependencies
└── results/               # Generated evaluation plots and reports
```

## Requirements

- Python 3.7+
- PyTorch 1.9+
- CUDA 10.2+ (optional, for GPU acceleration)

```
pip install -r requirements.txt
```

## Quick Start

```bash
python main.py
```

The script will:
1. Generate simulated array signals with random target positions
2. Train a ResNet model to predict 3D coordinates
3. Evaluate and save plots to `results/`

### Configuration

Edit the `config` dictionary in `main.py`:

```python
config = {
    'num_antennas_x': 4,        # URA antennas along x
    'num_antennas_y': 4,        # URA antennas along y
    'carrier_freq': 2.4e9,      # Carrier frequency (Hz)
    'sampling_rate': 50e6,      # Sampling rate (Hz)
    'num_samples': 1500,        # Total training samples
    'num_signal_samples': 512,  # Samples per signal
    'snr_range': (8, 25),       # SNR range (dB)
    'x_range': (-30, 30),       # X coordinate range (m)
    'y_range': (-30, 30),       # Y coordinate range (m)
    'z_range': (8, 35),         # Z / altitude range (m)
    'batch_size': 32,           # Training batch size
    'epochs': 120,              # Max training epochs
    'learning_rate': 2e-4,      # Learning rate
    'model_type': 'resnet',     # Model: 'cnn', 'resnet', or 'unet'
    'save_path': 'best_model_3d.pth',
}
```

### Using a Pretrained Model

```bash
python plot_results.py
```

## Models

| Model | Description |
|-------|-------------|
| **CNN** | 5-layer convolutional network with batch normalization, 3 fully-connected layers |
| **ResNet** | Residual blocks with Squeeze-and-Excitation (SE) attention, deeper architecture |
| **UNet** | Encoder-decoder structure with skip connections |

## Output

After training, `results/` contains:

- `training_history.png` — Training & validation loss curves
- `position_errors.png` — Error distribution histogram & box plot
- `3d_positions.png` — 3D true vs predicted position comparison
- `error_vs_distance.png` — Error vs target distance & altitude
- `coordinate_errors.png` — Per-axis (X/Y/Z) error distributions
- `evaluation_report.txt` — Summary statistics

## Technical Details

- **Array Type**: Uniform Rectangular Array (URA) with configurable dimensions
- **Signal Model**: Narrowband baseband signals with time delays across array elements
- **Multipath**: Ground reflection and random scattering paths
- **Path Loss**: Distance-based attenuation with configurable exponent
- **Loss Function**: Mean Squared Error (MSE) on normalized 3D coordinates
- **Optimizer**: AdamW with ReduceLROnPlateau scheduling

## License

[MIT](LICENSE)