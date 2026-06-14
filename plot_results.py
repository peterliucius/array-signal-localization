import os
import numpy as np
import torch

from signal_generator import SignalGenerator
from model import get_model
from dataset import create_dataloaders
from train import Trainer
from evaluate import Evaluator


def plot_results_from_checkpoint(
    checkpoint_path='best_model_3d.pth',
    model_type='resnet',
    num_antennas_x=4,
    num_antennas_y=4,
    carrier_freq=2.4e9,
    sampling_rate=50e6,
    num_samples=1500,
    num_signal_samples=512,
    snr_range=(8, 25),
    x_range=(-30, 30),
    y_range=(-30, 30),
    z_range=(8, 35),
    batch_size=32
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: CUDA not available, using CPU")
    else:
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    print("=" * 70)
    print("Plot Results from Trained Model")
    print("=" * 70)

    num_antennas = num_antennas_x * num_antennas_y

    print("\n[1/4] Generating simulation data...")
    print("-" * 70)
    generator = SignalGenerator(
        num_antennas_x=num_antennas_x,
        num_antennas_y=num_antennas_y,
        carrier_freq=carrier_freq,
        sampling_rate=sampling_rate,
        use_path_loss=True,
        path_loss_exponent=1.0,
        reference_distance=20.0,
    )
    signals, positions = generator.generate_dataset(
        num_samples=num_samples,
        num_signal_samples=num_signal_samples,
        snr_range=snr_range,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )
    print(f"Dataset generated! Signal shape: {signals.shape}")

    print("\n[2/4] Creating data loaders...")
    print("-" * 70)
    _, _, test_loader, norm_params = create_dataloaders(
        signals,
        positions,
        batch_size=batch_size,
        normalize=True,
        augment_train=False,
    )
    print(f"Test set: {len(test_loader.dataset)} samples")

    print("\n[3/4] Loading model and running test...")
    print("-" * 70)
    model = get_model(
        model_type=model_type,
        num_antennas=num_antennas,
        num_samples=num_signal_samples,
    )
    
    trainer = Trainer(model, device=device)
    trainer.load_model(checkpoint_path)
    
    test_results = trainer.test(test_loader, norm_params=norm_params)
    
    history = {
        'train_losses': [],
        'val_losses': [],
    }

    print("\n[4/4] Generating evaluation plots...")
    print("-" * 70)
    os.makedirs("results", exist_ok=True)
    model_suffix = f"_{model_type}"
    
    evaluator = Evaluator()
    evaluator.plot_position_errors(test_results, save_path=f"results/position_errors{model_suffix}.png")
    evaluator.plot_3d_positions(test_results, num_samples=100, save_path=f"results/3d_positions{model_suffix}.png")
    evaluator.plot_error_vs_distance(test_results, save_path=f"results/error_vs_distance{model_suffix}.png")
    evaluator.plot_coordinate_errors(test_results, save_path=f"results/coordinate_errors{model_suffix}.png")
    evaluator.generate_report(test_results, history, save_path=f"results/evaluation_report{model_suffix}.txt")
    
    print("All plots saved to results/")
    print("\n" + "=" * 70)
    print("Plotting complete!")
    print("=" * 70)


if __name__ == "__main__":
    plot_results_from_checkpoint(
        checkpoint_path='best_model_3d.pth',
        model_type='resnet',
    )