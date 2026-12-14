from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from dataset import (
    train_data,
    val_data,
    test_data,
    train_loader,
    val_loader
)
from model import create_model


device = torch.device("cuda")
model = create_model().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

epochs = 10
best_accuracy = 0.0
history = []

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("Model: ResNet-18")
print("Device:", torch.cuda.get_device_name(0))
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Test images:", len(test_data))

for epoch in range(epochs):
    model.train()

    running_loss = 0.0
    correct = 0

    for batch, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()

        if (batch + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch + 1}/{len(train_loader)}"
            )

    train_loss = running_loss / len(train_data)
    train_accuracy = correct / len(train_data)

    model.eval()

    val_loss = 0.0
    val_correct = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * labels.size(0)
            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

    val_loss /= len(val_data)
    val_accuracy = val_correct / len(val_data)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2%} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2%}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "models/resnet18.pth"
        )

        print("Best model saved.")

    pd.DataFrame(history).to_csv(
        "results/training_history.csv",
        index=False
    )

print("Training completed.")
print(f"Best validation accuracy: {best_accuracy:.2%}")
