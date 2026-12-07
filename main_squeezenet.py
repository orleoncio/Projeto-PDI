import argparse
import random
import statistics
from pathlib import Path

import torch

from data.hep2_dataset import create_dataloaders, create_kfold_dataloaders
from models.squeezenet import create_squeezenet
from optimizers.optimizer_factory import create_optimizer
from optimizers.sgd import SGDOptimizer
from training.test import evaluate_model, test_model
from training.train import train_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treinamento e avaliação da SqueezeNet no dataset HEp-2"
    )
    parser.add_argument(
        "--preprocessing",
        choices=["none", "contrast_expansion", "histogram_equalization"],
        default="none",
        help="Pré-processamento das imagens (padrão: none)",
    )
    parser.add_argument(
        "--optimizer",
        choices=["adam", "sgd"],
        default="adam",
        help="Otimizador usado no treino (padrão: adam)",
    )
    parser.add_argument(
        "--version",
        choices=["1.0", "1.1"],
        default="1.0",
        help="Versão da arquitetura (padrão: 1.0, usada no artigo)",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Inicializa o extrator com pesos ImageNet e ativa normalização por canal",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Desativa flips e rotações aleatórias no conjunto de treino",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Número de épocas de treinamento (padrão: 60)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamanho do lote (padrão: 32)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (padrão: 0.01 para SGD e 0.001 para Adam)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=2e-4,
        help="Penalização L2 dos pesos (padrão: 2e-4)",
    )
    parser.add_argument(
        "--scheduler",
        choices=["cosine", "linear", "none"],
        default=None,
        help="Agendador de LR (padrão: cosine para SGD, none para Adam)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Aplica normalização padrão por canal (mitiga deslocamento de média da equalização)",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Fração estratificada do treino reservada para validação (padrão: 0.1)",
    )
    parser.add_argument(
        "--kfold",
        type=int,
        default=0,
        help="Executa K-fold estratificado no conjunto de treino (0 desativa; recomendado: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente da divisão de validação e das transformações aleatórias",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Número de workers para leitura das imagens (padrão: 0)",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Ativa Mixed Precision (FP16) quando houver GPU CUDA",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Avalia o checkpoint existente sem treinar novamente",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Pula a avaliação no conjunto de teste durante comparação de hiperparâmetros",
    )
    return parser.parse_args()


def _set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_training_optimizer(
    model,
    optimizer_name,
    learning_rate,
    weight_decay,
    epochs,
    scheduler_name,
):
    optimizer = create_optimizer(
        optimizer_name,
        model,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = None
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-5,
        )
    elif scheduler_name == "linear":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: max(0.0, 1.0 - epoch / epochs),
        )
    return optimizer, scheduler


def create_run_optimizer(
    model,
    optimizer_name,
    learning_rate,
    learning_rate_overridden,
    weight_decay,
    epochs,
    scheduler_name,
    pretrained,
):
    """Cria a configuração do treino, com grupos diferenciais no SGD pré-treinado."""
    if (
        pretrained
        and optimizer_name == "sgd"
        and not learning_rate_overridden
        and scheduler_name == "cosine"
    ):
        optimizer = SGDOptimizer(
            [
                {"params": model.features.parameters(), "lr": 1e-3},
                {"params": model.classifier.parameters(), "lr": 3e-3},
            ],
            lr=1e-3,
            momentum=0.9,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-5,
        )
        return optimizer, scheduler

    return create_training_optimizer(
        model,
        optimizer_name,
        learning_rate,
        weight_decay,
        epochs,
        scheduler_name,
    )


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs deve ser pelo menos 1")
    if args.lr is not None and args.lr <= 0:
        raise ValueError("--lr deve ser maior que zero")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay não pode ser negativo")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction deve estar entre 0 e 1")
    if args.kfold == 1 or args.kfold < 0:
        raise ValueError("--kfold deve ser 0 (desativado) ou pelo menos 2")

    _set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_pretrained = args.pretrained
    normalize = args.normalize or use_pretrained
    use_augment = not args.no_augment
    preprocessing = args.preprocessing
    optimizer_name = args.optimizer
    prep_tag = "original" if preprocessing == "none" else preprocessing
    default_lr = 0.01 if optimizer_name == "sgd" else 1e-3
    learning_rate = args.lr if args.lr is not None else default_lr
    scheduler_name = args.scheduler or ("cosine" if optimizer_name == "sgd" else "none")
    differential_pretrained_sgd = (
        use_pretrained
        and optimizer_name == "sgd"
        and args.lr is None
        and scheduler_name == "cosine"
    )
    weight_decay = (
        0.0
        if use_pretrained and optimizer_name == "adam"
        else args.weight_decay
    )
    split_tag = f"kf{args.kfold}" if args.kfold >= 2 else f"val{args.validation_fraction:g}"
    validation_description = (
        "K-fold" if args.kfold >= 2 else f"{args.validation_fraction:.0%}"
    )
    norm_tag = "_norm" if normalize else ""
    augment_tag = "" if use_augment else "_noaug"
    pretrained_tag = "_imagenet" if use_pretrained else ""
    sched_tag = f"_{scheduler_name}" if optimizer_name == "sgd" and scheduler_name != "linear" else ""
    learning_rate_tag = (
        "0.001-0.003" if differential_pretrained_sgd else f"{learning_rate:g}"
    )
    learning_rate_description = (
        "features=0.001/classifier=0.003"
        if differential_pretrained_sgd
        else f"{learning_rate:g}"
    )
    weights_path = Path("results") / (
        f"squeezenet{args.version.replace('.', '')}_{prep_tag}_{optimizer_name}"
        f"_lr{learning_rate_tag}_wd{weight_decay:g}_{split_tag}"
        f"_ep{args.epochs}_bs{args.batch_size}_seed{args.seed}"
        f"{sched_tag}{norm_tag}{augment_tag}{pretrained_tag}.pth"
    )

    print(
        f"Dispositivo: {device} | Arquitetura: SqueezeNet {args.version} "
        f"({'ImageNet fine-tuning' if use_pretrained else 'do zero'}) | "
        f"Pré-processamento: {preprocessing} | Otimizador: {optimizer_name.upper()} | "
        f"Épocas: {args.epochs} | Batch size: {args.batch_size} | "
        f"LR: {learning_rate_description} | Weight decay: {weight_decay:g} | "
        f"Augment: {use_augment} | "
        f"Scheduler: {scheduler_name} | Normalize: {normalize} | "
        f"K-fold: {args.kfold or 'desativado'} | "
        f"Validação: {validation_description} | "
        f"AMP: {args.amp and use_cuda}"
    )

    folds = None
    validation_loader = None
    if args.kfold >= 2 and not args.eval_only:
        folds, train_loader, test_loader = create_kfold_dataloaders(
            n_splits=args.kfold,
            batch_size=args.batch_size,
            preprocessing=preprocessing,
            normalize=normalize,
            augment=use_augment,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            seed=args.seed,
        )
    elif args.eval_only or args.kfold >= 2:
        train_loader, test_loader = create_dataloaders(
            batch_size=args.batch_size,
            preprocessing=preprocessing,
            normalize=normalize,
            augment=use_augment,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            validation_fraction=0.0,
            seed=args.seed,
            exclude_test_duplicates=True,
        )
    else:
        train_loader, validation_loader, test_loader = create_dataloaders(
            batch_size=args.batch_size,
            preprocessing=preprocessing,
            normalize=normalize,
            augment=use_augment,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            exclude_test_duplicates=True,
        )

    print(f"Imagens de treinamento: {len(train_loader.dataset)}")
    if validation_loader is not None:
        print(f"Imagens de validação:   {len(validation_loader.dataset)}")
    if folds is not None:
        print(f"Folds estratificados:   {len(folds)}")
    print(f"Imagens de teste final: {len(test_loader.dataset)}")

    if args.eval_only:
        model = create_squeezenet(
            num_classes=6,
            version=args.version,
            pretrained=use_pretrained,
        ).to(device)
        print(f"Carregando pesos de: {weights_path}")
        model.load_state_dict(
            torch.load(weights_path, map_location=device, weights_only=True)
        )
    elif folds is not None:
        fold_metrics = []
        best_epochs = []
        for fold_number, (fold_train_loader, fold_validation_loader) in enumerate(folds, start=1):
            _set_seed(args.seed + fold_number)
            fold_model = create_squeezenet(
                num_classes=6,
                version=args.version,
                pretrained=use_pretrained,
            ).to(device)
            fold_optimizer, fold_scheduler = create_run_optimizer(
                fold_model,
                optimizer_name,
                learning_rate,
                args.lr is not None,
                weight_decay,
                args.epochs,
                scheduler_name,
                use_pretrained,
            )
            print(f"\n===== FOLD {fold_number}/{args.kfold} =====")
            fold_model, fold_info = train_model(
                model=fold_model,
                train_loader=fold_train_loader,
                optimizer=fold_optimizer,
                device=device,
                epochs=args.epochs,
                use_amp=args.amp,
                scheduler=fold_scheduler,
                val_loader=fold_validation_loader,
                max_grad_norm=2.0 if use_pretrained else None,
                return_training_info=True,
                validation_label="Val",
            )
            best_epochs.append(fold_info["best_epoch"])
            fold_metrics.append(
                evaluate_model(
                    fold_model,
                    fold_validation_loader,
                    device,
                    split_name=f"VALIDAÇÃO FOLD {fold_number}",
                )
            )
            del fold_model, fold_optimizer, fold_scheduler
            if use_cuda:
                torch.cuda.empty_cache()

        print(f"\n===== RESUMO {args.kfold}-FOLD (média ± desvio padrão) =====")
        for metric_name in ("accuracy", "precision", "recall", "f1"):
            values = [metrics[metric_name] * 100 for metrics in fold_metrics]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"{metric_name}: {mean:.2f}% ± {std:.2f} p.p.")

        # Refaz o modelo com todo o treino; o conjunto de teste continua independente.
        final_epochs = max(1, round(statistics.median(best_epochs)))
        _set_seed(args.seed + args.kfold + 1)
        model = create_squeezenet(
            num_classes=6,
            version=args.version,
            pretrained=use_pretrained,
        ).to(device)
        optimizer, scheduler = create_run_optimizer(
            model,
            optimizer_name,
            learning_rate,
            args.lr is not None,
            weight_decay,
            final_epochs,
            scheduler_name,
            use_pretrained,
        )
        print(
            "\n===== TREINO FINAL COM TODO O TREINO "
            f"({final_epochs} épocas: mediana dos melhores folds) ====="
        )
        model = train_model(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epochs=final_epochs,
            use_amp=args.amp,
            scheduler=scheduler,
            max_grad_norm=2.0 if use_pretrained else None,
        )
        weights_path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), weights_path)
        print(f"Modelo final salvo em: {weights_path}")
    else:
        model = create_squeezenet(
            num_classes=6,
            version=args.version,
            pretrained=use_pretrained,
        ).to(device)
        optimizer, scheduler = create_run_optimizer(
            model,
            optimizer_name,
            learning_rate,
            args.lr is not None,
            weight_decay,
            args.epochs,
            scheduler_name,
            use_pretrained,
        )
        model = train_model(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
            epochs=args.epochs,
            use_amp=args.amp,
            scheduler=scheduler,
            val_loader=validation_loader,
            max_grad_norm=2.0 if use_pretrained else None,
            validation_label="Val",
        )

        weights_path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), weights_path)
        print(f"Treinamento finalizado! Pesos salvos em: {weights_path}")

    if not args.skip_test:
        test_model(model=model, test_loader=test_loader, device=device)


if __name__ == "__main__":
    main()
