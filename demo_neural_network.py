from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from neural_network import (
    create_dataset,
    build_model,
    train_model,
    evaluate_model,
    count_parameters,
)


def main():

    torch.manual_seed(42)

    x_train, y_train, x_test, y_test = create_dataset()

    model = build_model()

    # Evaluate the untrained model.
    before = evaluate_model(model, x_test, y_test)

    # Train the neural network.
    history = train_model(
        model,
        x_train,
        y_train,
        epochs=500,
        learning_rate=0.01,
    )

    # Evaluate the trained model.
    after = evaluate_model(model, x_test, y_test)

    print("MoonLab-LearnDrive: PyTorch Practice")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"Training shape: {tuple(x_train.shape)}")
    print(f"Test shape: {tuple(x_test.shape)}")
    print(f"Trainable parameters: {count_parameters(model)}")
    print(f"Epochs: {len(history)}")

    print("\nTraining summary:")
    print(f"First recorded loss: {history[0]:.8f}")
    print(f"Last recorded loss: {history[-1]:.8f}")

    print("\nBefore training:")
    print(f"Test MSE: {before['mse']:.8f}")
    print(f"Test MAE: {before['mae']:.8f}")
    print(f"Maximum error: {before['max_error']:.8f}")

    print("\nAfter training:")
    print(f"Test MSE: {after['mse']:.8f}")
    print(f"Test MAE: {after['mae']:.8f}")
    print(f"Maximum error: {after['max_error']:.8f}")

    x = x_test.squeeze(1).numpy()
    target = y_test.squeeze(1).numpy()

    pred_before = before["prediction"].squeeze(1).numpy()
    pred_after = after["prediction"].squeeze(1).numpy()

    error = pred_after - target

    outside = np.count_nonzero(np.abs(pred_after) > 1.5)

    print(f"\nPrediction range: "
          f"[{pred_after.min():.6f}, "
          f"{pred_after.max():.6f}]")

    print(f"Predictions outside action limits: "
          f"{outside}/{len(x)}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    fig.suptitle(
        "MoonLab-LearnDrive: PyTorch Function Approximation",
        fontsize=17,
    )

    # 1. Training loss.
    ax = axes[0, 0]

    ax.plot(
        np.arange(1, len(history) + 1),
        history,
        color="tab:blue",
    )

    ax.set_title("Training Loss over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # 2. Function approximation.
    ax = axes[0, 1]

    ax.plot(
        x, target,
        "k--", linewidth=2,
        label="Target function",
    )

    ax.plot(
        x, pred_before,
        color="tab:orange",
        label="Before training",
    )

    ax.plot(
        x, pred_after,
        color="tab:blue",
        label="After training",
    )

    ax.set_title("Function Approximation")
    ax.set_xlabel("Heading error (rad)")
    ax.set_ylabel("Angular velocity (rad/s)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Test prediction error.
    ax = axes[1, 0]

    ax.plot(x, error, color="tab:red")
    ax.axhline(0, color="black", linestyle="--")

    ax.set_title("Test Prediction Error")
    ax.set_xlabel("Heading error (rad)")
    ax.set_ylabel("Prediction - target (rad/s)")
    ax.grid(True, alpha=0.3)

    # 4. Predicted vs target.
    ax = axes[1, 1]

    ax.scatter(
        target, pred_after,
        s=15, alpha=0.6,
        color="tab:blue",
        label="Test predictions",
    )

    lower = min(target.min(), pred_after.min())
    upper = max(target.max(), pred_after.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        "k--",
        label="Perfect prediction",
    )

    ax.set_title("Predicted vs Target")
    ax.set_xlabel("Target angular velocity (rad/s)")
    ax.set_ylabel("Predicted angular velocity (rad/s)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "P2.04_neural_network_demo.png"

    fig.savefig(output_path, dpi=150)

    print(f"\nFigure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
