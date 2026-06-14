import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import numpy as np
import torch

from signal_generator import SignalGenerator
from model import get_model
from dataset import create_dataloaders
from train import Trainer
from evaluate import Evaluator


def main():
    torch.set_num_threads(8)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: CUDA not available, using CPU")
    else:
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    print("=" * 70)
    print("Deep Learning based 3D Array Localization System")
    print("Task: URA Array + DOA + Path Loss")
    print("=" * 70)

    config = {
        "num_antennas_x": 4,
        "num_antennas_y": 4,
        "carrier_freq": 2.4e9,
        "sampling_rate": 50e6,
        "num_samples": 1500,
        "num_signal_samples": 512,
        "snr_range": (8, 25),
        "x_range": (-30, 30),
        "y_range": (-30, 30),
        "z_range": (8, 35),
        "batch_size": 32,
        "epochs": 120,
        "learning_rate": 2e-4,
        "save_path": "best_model_3d.pth",
        "early_stopping_patience": 30,
        "model_type": "resnet",
    }

    num_antennas = config["num_antennas_x"] * config["num_antennas_y"]

    print("\n[1/6] Generating simulation data...")
    print("-" * 70)
    generator = SignalGenerator(
        num_antennas_x=config["num_antennas_x"],
        num_antennas_y=config["num_antennas_y"],
        carrier_freq=config["carrier_freq"],
        sampling_rate=config["sampling_rate"],
        use_path_loss=True,
        path_loss_exponent=1.0,
        reference_distance=20.0,
    )
    signals, positions = generator.generate_dataset(
        num_samples=config["num_samples"],
        num_signal_samples=config["num_signal_samples"],
        snr_range=config["snr_range"],
        x_range=config["x_range"],
        y_range=config["y_range"],
        z_range=config["z_range"],
    )
    print("Dataset generated!")
    print(f"Signal shape: {signals.shape}")
    print(f"Position shape: {positions.shape}")
    print(f"x range: [{positions[:,0].min():.2f}, {positions[:,0].max():.2f}] m")
    print(f"y range: [{positions[:,1].min():.2f}, {positions[:,1].max():.2f}] m")
    print(f"z range: [{positions[:,2].min():.2f}, {positions[:,2].max():.2f}] m")

    print("\n[2/6] Creating data loaders...")
    print("-" * 70)
    train_loader, val_loader, test_loader, norm_params = create_dataloaders(
        signals,
        positions,
        batch_size=config["batch_size"],
        normalize=True,
        augment_train=False,
    )
    print(f"Train set: {len(train_loader.dataset)} samples")
    print(f"Val set: {len(val_loader.dataset)} samples")
    print(f"Test set: {len(test_loader.dataset)} samples")

    print("\n[3/6] Initializing model...")
    print("-" * 70)
    model = get_model(
        model_type=config["model_type"],
        num_antennas=num_antennas,
        num_samples=config["num_signal_samples"],
    )
    print(f"Model: {config['model_type']}")
    print(f"Antennas: {num_antennas} ({config['num_antennas_x']}x{config['num_antennas_y']})")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    print("\n[4/6] Training model...")
    print("-" * 70)
    trainer = Trainer(model, device=device)
    trainer.compile(
        learning_rate=config["learning_rate"],
        optimizer_type="adamw",
    )
    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=config["epochs"],
        norm_params=norm_params,
        save_path=config["save_path"],
        early_stopping_patience=config["early_stopping_patience"],
    )

    print("\n[5/6] Testing model...")
    print("-" * 70)
    trainer.load_model(config["save_path"])
    test_results = trainer.test(test_loader, norm_params=norm_params)

    print("\n[6/6] Generating evaluation plots...")
    print("-" * 70)
    os.makedirs("results", exist_ok=True)
    model_suffix = f"_{config['model_type']}"
    
    evaluator = Evaluator()
    evaluator.plot_training_history(history, save_path=f"results/training_history{model_suffix}.png")
    evaluator.plot_position_errors(test_results, save_path=f"results/position_errors{model_suffix}.png")
    evaluator.plot_3d_positions(test_results, num_samples=100, save_path=f"results/3d_positions{model_suffix}.png")
    evaluator.plot_error_vs_distance(test_results, save_path=f"results/error_vs_distance{model_suffix}.png")
    evaluator.plot_coordinate_errors(test_results, save_path=f"results/coordinate_errors{model_suffix}.png")
    evaluator.generate_report(test_results, history, save_path=f"results/evaluation_report{model_suffix}.txt")
    
    print("All plots saved to results/")

    print("\n" + "=" * 70)
    print("Training complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
