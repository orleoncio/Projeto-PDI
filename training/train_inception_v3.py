
import csv
from pathlib import Path

import torch
import torch.nn as nn


def train_model(
    model,
    train_loader,
    optimizer,
    device,
    epochs=30,
    use_amp=False,
    save_dir="results",
    experiment_name="inception_v3",
    resume=False
):

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = save_dir / f"{experiment_name}_checkpoint.pth"
    history_path = save_dir / f"{experiment_name}_history.csv"

    criterion = nn.CrossEntropyLoss()

    amp_enabled = use_amp and device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled
    )

    start_epoch = 0

    # Recuperar treinamento anterior
    if resume and checkpoint_path.exists():

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"]

        print(f"Retomando após a época {start_epoch}")

    # Inicializar histórico
    if start_epoch == 0:

        with open(history_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["epoch", "loss", "accuracy"])

    # Loop de treinamento
    for epoch in range(start_epoch, epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast(
                "cuda",
                enabled=amp_enabled
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_accuracy = correct / total

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {epoch_accuracy * 100:.2f}%",
            flush=True
        )

        # Salvar checkpoint de forma segura
        temp_path = checkpoint_path.with_suffix(".tmp")

        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict()
            },
            temp_path
        )

        temp_path.replace(checkpoint_path)

        # Registrar métricas
        with open(history_path, "a", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                epoch + 1,
                epoch_loss,
                epoch_accuracy
            ])

    return model
