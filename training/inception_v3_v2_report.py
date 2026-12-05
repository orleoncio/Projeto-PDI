"""Export the final V2 metrics, comparisons, figures and factorial effects."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from training.inception_v3_v2_checkpoints import _atomic_file, write_text
from training.inception_v3_v2_paths import REPOSITORY_ROOT


METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
ARTICLE_PERCENT = {
    ("none", "sgd"): (97.83, 97.15, 97.79, 97.45),
    ("none", "adam"): (97.54, 97.64, 97.28, 97.45),
    ("contrast_expansion", "sgd"): (96.54, 96.44, 96.16, 96.27),
    ("contrast_expansion", "adam"): (96.65, 96.66, 96.13, 96.38),
    ("histogram_equalization", "sgd"): (95.29, 94.79, 95.14, 94.95),
    ("histogram_equalization", "adam"): (95.04, 94.36, 94.97, 94.64),
}
DESIGNS = {
    "I": ("none", "contrast_expansion"),
    "II": ("histogram_equalization", "contrast_expansion"),
}
HISTORICAL = REPOSITORY_ROOT / "results/inception_v3/30_epochs/metrics"


def factorial(values):
    y1, y2, y3, y4 = (100 * value for value in values)
    coefficients = {
        "A": (-y1 + y2 - y3 + y4) / 4,
        "B": (-y1 - y2 + y3 + y4) / 4,
        "AB": (y1 - y2 - y3 + y4) / 4,
    }
    total = sum(4 * value**2 for value in coefficients.values())
    result = {"mean_accuracy_percent": (y1 + y2 + y3 + y4) / 4}
    for name, value in coefficients.items():
        result[f"q_{name}"] = value
        result[f"effect_{name}_pp"] = 2 * value
        result[f"contribution_{name}_percent"] = 100 * (4 * value**2) / total if total else None
    return result


def _factorial_rows(summary, baseline):
    rows = []
    for group, data in (("V2", summary), ("baseline", baseline)):
        for (role, variant), frame in data.groupby(["role", "variant"], sort=False):
            response = frame.set_index(["preprocessing", "optimizer"])["test_accuracy"]
            for experiment, levels in DESIGNS.items():
                values = [response[prep, opt] for prep in levels for opt in ("sgd", "adam")]
                rows.append({"source": group, "role": role, "variant": variant,
                             "experiment": experiment, **factorial(values)})
    return rows


def _baseline():
    historical = pd.read_csv(HISTORICAL / "inception_v3_batchnorm_full_comparison.csv")
    rows = []
    for _, row in historical.iterrows():
        prep, opt = row["experiment"].rsplit("_", 1)
        prep = "none" if prep == "original" else prep
        for variant in ("original", "recalibrated"):
            old_names = ("accuracy", "precision", "recall", "f1_score")
            rows.append({"preprocessing": prep, "optimizer": opt, "role": "V1_epoch_30", "variant": variant,
                         **{f"test_{metric}": float(row[f"{old}_{variant}"]) / 100
                            for metric, old in zip(METRICS, old_names, strict=True)}})
    for (prep, opt), values in ARTICLE_PERCENT.items():
        rows.append({"preprocessing": prep, "optimizer": opt, "role": "article_table_3", "variant": "published",
                     **{f"test_{metric}": value / 100 for metric, value in zip(METRICS, values, strict=True)}})
    return pd.DataFrame(rows)


def _summary(results):
    rows = []
    for result in results:
        row = {key: result[key] for key in ("preprocessing", "optimizer", "role", "epoch", "variant", "preferred")}
        for split in ("train", "validation", "test"):
            row.update({f"{split}_{key}": result[split][key] for key in ("loss", *METRICS)})
        for split in ("validation", "test"):
            row[f"train_{split}_accuracy_gap_pp"] = 100 * (row["train_accuracy"] - row[f"{split}_accuracy"])
        rows.append(row)
    return pd.DataFrame(rows)


def _comparisons(summary, baselines):
    rows = []
    for (prep, opt), frame in summary.groupby(["preprocessing", "optimizer"], sort=False):
        scenario = frame.set_index(["role", "variant"])
        baseline = baselines[(baselines.preprocessing == prep) & (baselines.optimizer == opt)]
        baseline = baseline.set_index(["role", "variant"])

        def add(label, left, right, role, variant):
            rows.append({"preprocessing": prep, "optimizer": opt, "comparison": label, "role": role,
                         "variant": variant,
                         **{f"{metric}_delta_pp": 100 * (left[f"test_{metric}"] - right[f"test_{metric}"])
                            for metric in METRICS}})

        for variant in ("original", "recalibrated"):
            add("epoch_60_minus_epoch_30", scenario.loc[("epoch_60", variant), :],
                scenario.loc[("epoch_30", variant), :], "epoch_60", variant)
            add("best_minus_epoch_60", scenario.loc[("best", variant), :],
                scenario.loc[("epoch_60", variant), :], "best", variant)
        for role in ("epoch_30", "epoch_60", "best"):
            add("recalibrated_minus_original", scenario.loc[(role, "recalibrated"), :],
                scenario.loc[(role, "original"), :], role, "recalibrated")
            for variant in ("original", "recalibrated"):
                add("V2_minus_V1", scenario.loc[(role, variant), :],
                    baseline.loc[("V1_epoch_30", variant), :], role, variant)
                add("V2_minus_article", scenario.loc[(role, variant), :],
                    baseline.loc[("article_table_3", "published"), :], role, variant)
    return rows


def _save_figure(figure, path):
    try:
        with _atomic_file(path, "wb") as stream:
            figure.savefig(stream, format="png", dpi=150)
    finally:
        plt.close(figure)


def export_report(paths, group, output, results):
    summary = _summary(results)
    baseline = _baseline()
    for (prep, opt), frame in summary.groupby(["preprocessing", "optimizer"], sort=False):
        label = f"{prep}--{opt}"
        history_file = paths.file("metrics", "history.csv", run_id=f"official--{group}--{label}")
        history = pd.read_csv(history_file)
        if list(history["epoch"]) != list(range(1, 61)):
            raise ValueError(f"Histórico de treino incompleto: {history_file}")
        frame_indices = frame.index
        summary.loc[frame_indices, "training_and_validation_seconds"] = history["seconds"].sum()
        write_text(output.path(f"{label}--history.csv", kind="metrics", create_parent=True),
                   history.to_csv(index=False))
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Perda", "Acurácia"), strict=True):
            ax.plot(history["epoch"], history[f"train_{metric}"], label="Treino")
            ax.plot(history["epoch"], history[f"validation_{metric}"], label="Validação")
            ax.set(title=title, xlabel="Época")
            ax.legend()
        _save_figure(figure, output.path(f"{label}--curves.png", kind="figures", create_parent=True))
    for result in results:
        if result["preferred"]:
            figure, ax = plt.subplots(figsize=(6, 5), layout="constrained")
            matrix = np.asarray(result["test"]["confusion"])
            ConfusionMatrixDisplay(matrix, display_labels=range(6)).plot(ax=ax, colorbar=False)
            ax.set(xlabel="Classe prevista", ylabel="Classe real")
            label = f"{result['preprocessing']}--{result['optimizer']}"
            _save_figure(figure, output.path(f"{label}--confusion.png", kind="figures", create_parent=True))
    tables = {
        "summary.csv": summary,
        "baselines.csv": baseline,
        "factorial.csv": pd.DataFrame(_factorial_rows(summary, baseline)),
        "comparisons.csv": pd.DataFrame(_comparisons(summary, baseline)),
    }
    for name, table in tables.items():
        write_text(output.path(name, kind="metrics", create_parent=True), table.to_csv(index=False))
    write_text(output.path("details.json", kind="metrics"),
               json.dumps(results, indent=2, allow_nan=False) + "\n")
