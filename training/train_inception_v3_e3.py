"""Fine-tune Inception V3 ImageNet using the frozen E2 protocol."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from PIL import __version__ as pillow_version
import torch
from torchvision import __version__ as torchvision_version
from torchvision.models import Inception_V3_Weights, inception_v3

from data.inception_v3_split import SPLIT_FILENAME, write_manifest
from models.inception_v3 import create_inception_v3
from optimizers.optimizer_factory import create_optimizer
from training.inception_v3_e3_protocol import (
    COUNTS, E2_DATASET_SHA256, MANIFEST, OUTPUT_ROOT, REPOSITORY_ROOT, SPLIT_SHA256,
    TRAINING_PROTOCOL, audit_manifest, digest, historical_configuration, identifier,
    optimizer_settings, output_paths, read_json, report_key, run_key,
)
from training.inception_v3_v2_checkpoints import write_text
from training.inception_v3_v2_immutable import ImmutableCheckpointStore
from training.reproducibility import set_seed
from training.train_inception_v3_v2 import create_training_loaders, train_model


WEIGHTS = Inception_V3_Weights.IMAGENET1K_V1
INITIALIZATION = "Inception_V3_Weights.IMAGENET1K_V1"
WEIGHTS_SHA256 = "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef"
# Hashes dos trechos exatos de bf211aca:data/hep2_dataset.py, cujo arquivo é atestado pela E2.
E2_DATASET_DEFINITIONS = {
    "RandomRotate90": "8a667c243bee1703854f5a338b87429edd68e4eacc7ebc6a81476acb843186b4",
    "Hep2Dataset": "5e860daaf5c4788b0baadcf41df783a111262bc78c03fdc73d04508316e2798b",
    "get_original_transform": "8bc5b1b86415ca06c8675b52e31e6a115e2525db8b1e16536dda5fa78c79fc1d",
    "get_train_transform": "6df95115398638d2a5a43610625522e8ccfa915f4f3121bb630cada6fe73bf93",
}


def verify_e2_sources(historical):
    dataset = "data/hep2_dataset.py"
    old = historical["source_sha256"]
    if old[dataset] != E2_DATASET_SHA256:
        raise ValueError("O hash histórico do carregador de dados diverge da E2 publicada")
    source = (REPOSITORY_ROOT / dataset).read_text(encoding="utf-8")
    definitions = {
        node.name: sha256(ast.get_source_segment(source, node).encode()).hexdigest()
        for node in ast.parse(source).body if getattr(node, "name", None) in E2_DATASET_DEFINITIONS
    }
    if definitions != E2_DATASET_DEFINITIONS:
        raise ValueError("O carregamento ou as transformações usados pela E2 foram modificados")
    reused = (set(old) | {"training/inception_v3_v2_immutable.py"}) - {"main_inception_v3_60epochs.py"}
    sources = {name: digest(REPOSITORY_ROOT / name) for name in sorted(reused)}
    for name in sources.keys() & old.keys() - {dataset}:
        if sources[name] != old[name]:
            raise ValueError(f"O código reutilizado diverge da execução histórica: {name}")
    for name in ("training/inception_v3_e3_protocol.py", "training/train_inception_v3_e3.py"):
        sources[name] = digest(REPOSITORY_ROOT / name)
    return sources


def pretrained_source():
    filename = Path(urlsplit(WEIGHTS.url).path).name
    cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS.url, str(cached), hash_prefix=WEIGHTS_SHA256)
    checksum = digest(cached)
    if checksum != WEIGHTS_SHA256:
        raise ValueError(f"Arquivo ImageNet diverge do hash publicado pelo TorchVision: {cached}")
    return {"version": INITIALIZATION, "url": WEIGHTS.url, "sha256": checksum}


def inference_model():
    """Instantiate the E3 state-dict layout without downloading initial weights."""
    return inception_v3(weights=None, aux_logits=False, transform_input=False,
                        num_classes=TRAINING_PROTOCOL["classes"], init_weights=False)


def initialized_model():
    """Replay the historical CPU classifier and isolate pretrained setup from the training RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(TRAINING_PROTOCOL["seed"])
        historical = create_inception_v3(num_classes=TRAINING_PROTOCOL["classes"])
        post_init_rng = torch.get_rng_state()
        pretrained = inception_v3(weights=WEIGHTS, init_weights=False)
        pretrained.AuxLogits = None
        pretrained.aux_logits = False
        pretrained.transform_input = False
        pretrained.fc = historical.fc
        historical_shapes = {name: tensor.shape for name, tensor in historical.state_dict().items()}
        pretrained_shapes = {name: tensor.shape for name, tensor in pretrained.state_dict().items()}
        if historical_shapes != pretrained_shapes or not all(p.requires_grad for p in pretrained.parameters()):
            raise ValueError("A estrutura final da E3 diverge da E2 ou contém parâmetros congelados")
        head_hashes = {name: sha256(tensor.detach().numpy().tobytes()).hexdigest()
                       for name, tensor in pretrained.fc.state_dict().items()}
    return pretrained, post_init_rng, head_hashes


def environment(device):
    cuda = device.type == "cuda"
    return {
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cuda_devices": torch.cuda.device_count() if cuda else 0,
        "python": platform.python_version(), "platform": platform.machine(),
        "torch": str(torch.__version__), "torchvision": torchvision_version,
        "numpy": np.__version__, "pandas": pd.__version__, "pillow": pillow_version,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cuda else None,
        "torch_threads": torch.get_num_threads(),
    }


def _configuration(preprocessing, optimizer, device, historical, *, smoke):
    return {
        **TRAINING_PROTOCOL, **optimizer_settings(optimizer),
        "mode": "smoke" if smoke else "official",
        "epochs": 2 if smoke else TRAINING_PROTOCOL["epochs"],
        "milestones": [2] if smoke else TRAINING_PROTOCOL["milestones"],
        "amp": device.type == "cuda",
        # AMP can skip the first optimizer steps while reducing its initial scale.
        **({"smoke_train_batches": 16 if device.type == "cuda" else 2} if smoke else {}),
        "preprocessing": preprocessing, "optimizer": optimizer, "initialization": INITIALIZATION,
        "transform_input": False, "early_stopping": False, "source_sha256": verify_e2_sources(historical),
        "pretrained_weights": pretrained_source(), "environment": environment(device),
    }


def _verify_smoke_batch(model, inputs, logits):
    if not model.training:
        return
    expected = (TRAINING_PROTOCOL["batch_size"], 3, 224, 224)
    if inputs[0].shape != expected or logits.shape != (len(inputs[0]), TRAINING_PROTOCOL["classes"]):
        raise RuntimeError(f"Forma inesperada no smoke test: {inputs[0].shape} → {logits.shape}")
    if logits.is_cuda and logits.dtype != torch.float16:
        raise RuntimeError(f"AMP em CUDA não produziu logits float16: {logits.dtype}")


def run_scenario(paths, group, preprocessing, optimizer, dataset_root, records, device, *,
                 resume=False, smoke=False):
    torch.set_num_threads(1)
    historical = historical_configuration(preprocessing, optimizer)
    configuration = _configuration(preprocessing, optimizer, device, historical, smoke=smoke)
    store = ImmutableCheckpointStore(paths, run_key(group, preprocessing, optimizer))
    with store.writer():
        if not smoke and paths.file("configs", "selection.json", run_id=report_key(group)).exists():
            raise ValueError("As escolhas desta execução estão congeladas")
        config_path = store.path("config.json", kind="configs", create_parent=True)
        if config_path.exists() != resume:
            raise ValueError("Use RESUME apenas para um cenário existente com o mesmo RUN_ID")
        set_seed(configuration["seed"])
        loaders = create_training_loaders(dataset_root, records, {**configuration, "mode": "official"}, device)
        if smoke:
            batch_size = configuration["batch_size"]
            train_samples = configuration["smoke_train_batches"] * batch_size
            loaders["train"].dataset.indices = loaders["train"].dataset.indices[:train_samples]
            loaders["validation"].dataset.indices = loaders["validation"].dataset.indices[:batch_size]
        model, post_init_rng, head_hashes = initialized_model()
        torch.set_rng_state(post_init_rng)
        configuration["classifier"] = {"method": "E2 CPU reconstruction", "sha256": head_hashes}
        if resume:
            if read_json(config_path)["configuration"] != configuration:
                raise ValueError("A configuração não corresponde à execução persistida")
        else:
            write_text(config_path, json.dumps({
                "configuration": configuration, "e2_environment": historical["environment"],
                "e2_dataset_sha256": E2_DATASET_SHA256,
                "e2_dataset_definitions_sha256": E2_DATASET_DEFINITIONS,
            }, indent=2) + "\n")
        if smoke and resume:
            state = store.read_published_state()
            if state is None or state["latest"]["epoch"] not in (1, 2):
                raise ValueError("O smoke test ainda não publicou a época 1; use outro SMOKE_RUN_ID")
        model.to(device)
        if smoke:
            model.register_forward_hook(_verify_smoke_batch)
        optim = create_optimizer(optimizer, model, lr=configuration["learning_rate"],
                                 momentum=configuration["momentum"] or 0.0,
                                 weight_decay=configuration["weight_decay"])
        with store.path("training.log", kind="logs", create_parent=True).open(
            "a", encoding="utf-8", buffering=1
        ) as stream:
            def log(message):
                print(message, flush=True)
                stream.write(message + "\n")

            log(f"{store.run_id} | {configuration['environment']} | ImageNet {configuration['pretrained_weights']['sha256']}")
            if smoke and configuration["amp"]:
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            history = train_model(model, optim, loaders, device, configuration, store,
                                  stop_after=1 if smoke and not resume else None, log=log)
            if smoke:
                _smoke_summary(store, configuration, history, resume, perf_counter() - started, log)
                if configuration["amp"]:
                    log(f"Pico CUDA alocado: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB.")


def _smoke_summary(store, configuration, history, resume, elapsed, log):
    payload, base = store.load(configuration)
    expected = 2 if resume else 1
    if base is None or payload["epoch"] != expected or len(history) != expected:
        raise RuntimeError("A pausa ou a retomada do smoke test terminou na época errada")
    if configuration["amp"] and not payload["scaler"]:
        raise RuntimeError("Estado do AMP ausente do checkpoint CUDA")
    optimizer = payload["optimizer"]
    expected_parameters = {parameter for group in optimizer["param_groups"] for parameter in group["params"]}
    log(f"Estado do otimizador em {len(optimizer['state'])}/{len(expected_parameters)} parâmetros.")
    if configuration["amp"]:
        log(f"Escala AMP no checkpoint: {payload['scaler']['scale']:g}.")
    if resume and set(optimizer["state"]) != expected_parameters:
        raise RuntimeError("Nem todos os parâmetros receberam estado do otimizador no smoke test; "
                           "consulte a escala AMP e a contagem de parâmetros no log")
    state = store.read_published_state()
    snapshot = store.path(state["latest"]["file"]).stat().st_size
    export = max(store.path(item["file"], kind="models").stat().st_size for item in state["exports"].values())
    seconds = sum(row["seconds"] for row in history) / len(history)
    # Scale by train batches; the validation workload has a smaller expansion factor.
    batch_size = configuration["batch_size"]
    official_batches = (COUNTS["train"] + batch_size - 1) // batch_size
    approximate_seconds = seconds * official_batches / configuration["smoke_train_batches"] * 60
    log(f"Smoke: época {expected}/2, {seconds:.2f} s/época curta, "
        f"{elapsed:.2f} s na chamada com checkpoints, snapshot {snapshot / 2**20:.1f} MiB, "
        f"exportação {export / 2**20:.1f} MiB.")
    log(f"Projeção por cenário: {approximate_seconds / 3600:.2f} h de computação "
        f"(extrapolação curta, sem I/O) e {(2 * snapshot + 3 * export) / 2**30:.2f} GiB retidos; "
        "reserve espaço adicional para a gravação em andamento.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train"))
    parser.add_argument("--run-id", required=True, type=identifier)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--preprocessing", choices=("none", "contrast_expansion", "histogram_equalization"))
    parser.add_argument("--optimizer", choices=("sgd", "adam"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-training", action="store_true")
    args = parser.parse_args()
    smoke = args.action == "smoke"
    if not smoke and (not args.confirm_training or not args.preprocessing or not args.optimizer
                      or args.device != "cuda"):
        parser.error("Treino oficial exige cenário, otimizador, CUDA e --confirm-training")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponível; selecione uma GPU no Colab")
    device = torch.device(args.device)
    records = audit_manifest(args.dataset_root)
    if smoke and device.type == "cpu":
        paths = output_paths(Path("/tmp") / "projeto-pdi-e3-smoke")
    else:
        paths = output_paths(OUTPUT_ROOT / "smoke" if smoke else OUTPUT_ROOT)
    manifest = paths.file("splits", SPLIT_FILENAME, create_parent=True)
    content = MANIFEST.read_bytes()
    if sha256(content).hexdigest() != SPLIT_SHA256:
        raise ValueError("O manifesto mudou depois da auditoria")
    write_manifest(manifest, content)
    if smoke:
        scenarios = [("none", optimizer) for optimizer in ((args.optimizer,) if args.optimizer else ("sgd", "adam"))]
    else:
        scenarios = [(args.preprocessing, args.optimizer)]
    for prep, optimizer in scenarios:
        run_scenario(paths, args.run_id, prep, optimizer, args.dataset_root, records, device,
                     resume=args.resume, smoke=smoke)


if __name__ == "__main__":
    main()
