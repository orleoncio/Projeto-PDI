"""Train and validate Inception V3 using epoch-boundary checkpoints."""

import csv
import io
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data.hep2_dataset import Hep2Dataset, get_original_transform, get_train_transform
from training.inception_v3_v2_checkpoints import FORMAT_VERSION, LATEST, write_text


def _first_sample_per_class(indices, records):
    selected = {}
    for index in indices:
        selected.setdefault(records[index].label, index)
        if len(selected) == 6:
            break
    return list(selected.values())


def create_training_loaders(dataset_root, records, configuration, device):
    """Use the audited train CSV order to bind training and validation indices."""
    source_records = [record for record in records if record.path.startswith("train/")]
    options = {
        "batch_size": configuration["batch_size"],
        "num_workers": configuration["num_workers"],
        "pin_memory": device.type == "cuda",
    }
    loaders = {}
    preprocessing = configuration["preprocessing"]
    for split, transform in (
        ("train", get_train_transform(preprocessing)),
        ("validation", get_original_transform(preprocessing)),
    ):
        indices = [index for index, record in enumerate(source_records) if record.split == split]
        if configuration["mode"] == "smoke":
            indices = _first_sample_per_class(indices, source_records)
        dataset = Hep2Dataset(dataset_root / "train.csv", dataset_root / "train", transform)
        generator = torch.Generator().manual_seed(configuration["seed"] + int(split == "validation"))
        loaders[split] = DataLoader(
            Subset(dataset, indices), shuffle=split == "train", generator=generator, **options
        )
    return loaders


def _capture_rng(loaders, device):
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "loaders": {name: loader.generator.get_state() for name, loader in loaders.items()},
    }


def _restore_rng(states, loaders, device):
    random.setstate(states["python"])
    name, keys, position, has_gauss, cached_gaussian = states["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(states["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(states["cuda"])
    for name, loader in loaders.items():
        loader.generator.set_state(states["loaders"][name])


def _run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=training and scaler.is_enabled()):
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * labels.numel()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    if total == 0 or not math.isfinite(loss_sum):
        raise ValueError("Partição vazia ou perda não finita durante a época")
    return loss_sum / total, correct / total


def _rank(metrics):
    return metrics["validation_accuracy"], -metrics["validation_loss"], -metrics["epoch"]


def _write_history(path, history):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=history[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(history)
    write_text(path, output.getvalue())


def train_model(model, optimizer, loaders, device, configuration, store, *, stop_after=None, log=print):
    """Run under the store's writer lock. Stop boundaries are used in short tests."""
    scaler = torch.amp.GradScaler("cuda", enabled=configuration["amp"])
    loss_fn = nn.CrossEntropyLoss()
    history, best, best_model = [], None, None
    saved, base = store.load(configuration)
    history_path = store.path("history.csv", kind="metrics", create_parent=True)
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        _restore_rng(saved["rng"], loaders, device)
        history, best = saved["history"], saved["best"]
        best_model = saved["model"] if best["epoch"] == saved["epoch"] else saved["best_model"]
        _write_history(history_path, history)
        source = "último checkpoint" if base["name"] == LATEST else "checkpoint anterior íntegro"
        log(f"Retomada após a época {saved['epoch']} pelo {source}.")
        del saved

    target = configuration["epochs"] if stop_after is None else min(stop_after, configuration["epochs"])
    for epoch in range(len(history) + 1, target + 1):
        started = perf_counter()
        train_loss, train_accuracy = _run_epoch(model, loaders["train"], loss_fn, device, optimizer, scaler)
        validation_loss, validation_accuracy = _run_epoch(model, loaders["validation"], loss_fn, device)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "seconds": perf_counter() - started,
        }
        history.append(metrics)
        if best is None or _rank(metrics) > _rank(best):
            best = metrics
            best_model = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        payload = {
            "format_version": FORMAT_VERSION,
            "configuration": configuration,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": _capture_rng(loaders, device),
            "history": history,
            "best": best,
            "best_model": None if best["epoch"] == epoch else best_model,
        }
        base = store.save(payload, base, configuration["milestones"])
        _write_history(history_path, history)
        log(
            f"Época {epoch}/{configuration['epochs']} | "
            f"treino: loss {train_loss:.4f}, acc {train_accuracy:.2%} | "
            f"validação: loss {validation_loss:.4f}, acc {validation_accuracy:.2%} | "
            f"{metrics['seconds']:.1f}s"
        )
    if history:
        log(f"Tempo acumulado de treino e validação: {sum(row['seconds'] for row in history):.1f}s")
    return history
