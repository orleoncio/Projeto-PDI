
import argparse
import json
from pathlib import Path

import torch

from data.hep2_dataset import create_dataloaders
from models.inception_v3 import create_inception_v3
from optimizers.optimizer_factory import create_optimizer
from training.train_inception_v3 import train_model
from training.reproducibility import set_seed
from training.test import test_model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preprocessing",
        choices=[
            "none",
            "contrast_expansion",
            "histogram_equalization"
        ],
        default="none"
    )

    parser.add_argument(
        "--optimizer",
        choices=["adam", "sgd"],
        default="sgd"
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--save-dir",
        default="/content/drive/MyDrive/Projeto-PDI/InceptionV3"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    prep_tag = (
        "original"
        if args.preprocessing == "none"
        else args.preprocessing
    )

    experiment_name = (
        f"inception_v3_{prep_tag}_{args.optimizer}"
    )

    checkpoint_path = (
        save_dir / f"{experiment_name}_checkpoint.pth"
    )

    if checkpoint_path.exists() and not args.resume:
        raise RuntimeError(
            "Checkpoint existente. Use --resume para continuar."
        )

    print("Dispositivo:", device)
    print("Arquitetura: Inception V3")
    print("Experimento:", experiment_name)
    print("Pré-processamento:", args.preprocessing)
    print("Otimizador:", args.optimizer)
    print("Épocas:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Seed:", args.seed)
    print("AMP:", args.amp)
    print("Retomada:", args.resume)

    # Registrar configuração experimental
    config_path = (
        save_dir / f"{experiment_name}_config.json"
    )

    if not checkpoint_path.exists():
        with open(config_path, "w") as file:
            json.dump(vars(args), file, indent=4)

    # Dataset
    train_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        preprocessing=args.preprocessing,
        normalize=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda"
    )

    # Modelo
    model = create_inception_v3(
        num_classes=6
    ).to(device)

    # Otimizador
    optimizer = create_optimizer(
        args.optimizer,
        model
    )

    # Treinamento
    model = train_model(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        use_amp=args.amp,
        save_dir=save_dir,
        experiment_name=experiment_name,
        resume=args.resume
    )

    # Salvar modelo final
    weights_path = (
        save_dir / f"{experiment_name}_final.pth"
    )

    torch.save(
        model.state_dict(),
        weights_path
    )

    print("Modelo final salvo em:", weights_path)

    # Avaliação
    test_model(
        model=model,
        test_loader=test_loader,
        device=device
    )


if __name__ == "__main__":
    main()
