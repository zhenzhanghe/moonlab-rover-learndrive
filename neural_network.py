import math

import torch
from torch import nn


def target_function(x):
    # Generate target angular velocity.
    return torch.clamp(2.0 * x, -1.5, 1.5)


def create_dataset():
    # Create training and independent test samples.

    x_train = torch.linspace(
        -math.pi, math.pi, 200,
        dtype=torch.float32
    ).reshape(-1, 1)

    # Test inputs are midpoints between training inputs.
    x_test = (x_train[:-1] + x_train[1:]) / 2.0

    y_train = target_function(x_train)
    y_test = target_function(x_test)

    return x_train, y_train, x_test, y_test


def build_model():
    # Build a multilayer perceptron. MLP

    # Build a 1 -> 16 -> 16 -> 1 MLP.
    # Use ReLU after each hidden layer.
    model = nn.Sequential(
        nn.Linear(1, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 1),        
    )
    return model


def build_training_components(model, learning_rate=0.01):
    # Create the loss function and optimizer.
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = learning_rate
    )

    return criterion, optimizer


def train_model(
    model,
    x_train,
    y_train,
    epochs=500,
    learning_rate=0.01,
):
    # Train the model and record loss history.

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    model.train()

    criterion, optimizer = build_training_components(
        model, learning_rate
    )

    history = []

    for epoch in range(epochs):

        # 1. Forward pass
        prediction = model(x_train)
        # 2. Calculate loss
        loss = criterion(prediction, y_train)
        # 3. Clear gradients
        optimizer.zero_grad()
        # 4. Backpropagation
        loss.backward()
        # 5. Update parameters
        optimizer.step()

        history.append(loss.item()) # 将单元素 Tensor 转换为 Python 数值

    return history


def evaluate_model(model, x, y):
    # Evaluate prediction accuracy without gradients.

    model.eval()

    with torch.no_grad():
        prediction = model(x)

        error = prediction - y

        mse = torch.mean(error ** 2).item()
        mae = torch.mean(torch.abs(error)).item()
        max_error = torch.max(torch.abs(error)).item()

    return {
        "prediction": prediction,
        "mse": mse,
        "mae": mae,
        "max_error": max_error,
    }


def count_parameters(model):
    # Count trainable model parameters.

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
