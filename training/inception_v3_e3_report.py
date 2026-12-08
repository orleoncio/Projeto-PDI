"""Read published E2 evidence and export the comparisons for an evaluated E3 group."""

import csv
from io import StringIO
from itertools import product
import json
from math import prod
from zipfile import ZIP_DEFLATED, ZipFile

from training.inception_v3_e3_protocol import (
    METRICS, REPOSITORY_ROOT, ROLES, SCENARIOS, SPLIT_SHA256, digest, historical_configuration,
    historical_files, read_csv, read_json,
)


VERSIONED_REPORTS = REPOSITORY_ROOT / "results/inception_v3/transfer_learning"
DESIGNS = {
    "I": ("none", "contrast_expansion"),
    "II": ("histogram_equalization", "contrast_expansion"),
}


def historical_results():
    paths = historical_files()
    selection = read_json(paths["selection"])
    if selection["split_sha256"] != SPLIT_SHA256:
        raise ValueError("A seleção histórica pertence a outra partição")
    choices = {(row["preprocessing"], row["optimizer"]): row for row in selection["scenarios"]}
    details = {(row["preprocessing"], row["optimizer"], row["role"]): row
               for row in read_json(paths["details"]) if row["variant"] == "original"}
    summary = {(row["preprocessing"], row["optimizer"], row["role"]): row
               for row in read_csv(paths["summary"]) if row["variant"] == "original"}
    selection_sha256 = digest(paths["selection"])
    histories, results = {}, []
    for prep, opt in SCENARIOS:
        label = f"{prep}--{opt}"
        histories[label] = [{key: int(value) if key == "epoch" else float(value)
                             for key, value in row.items()} for row in read_csv(paths[label])]
        history = histories[label]
        if [row["epoch"] for row in history] != list(range(1, 61)):
            raise ValueError(f"Histórico E2 incompleto: {label}")
        best = max(history, key=lambda row: (row["validation_accuracy"], -row["validation_loss"], -row["epoch"]))
        roles = {"epoch_30": 30, "epoch_60": 60, "best": best["epoch"]}
        if choices[prep, opt]["roles"] != roles:
            raise ValueError(f"Seleção E2 diverge do histórico: {label}")
        for role, epoch in roles.items():
            key = prep, opt, role
            row, published = details[key], summary[key]
            checkpoint = choices[prep, opt]["epochs"][str(epoch)]["original"]
            if (row["epoch"] != epoch or int(published["epoch"]) != epoch or row["identity"] != {
                "selection_sha256": selection_sha256, "model_sha256": checkpoint["sha256"],
            }):
                raise ValueError(f"Checkpoint E2 diverge da seleção publicada: {key}")
            results.append(row)
    baselines = [
        {**row, "source": "E1" if row["role"] == "V1_epoch_30" else "Artigo"}
        for row in read_csv(paths["baselines"]) if row["variant"] in {"original", "published"}
    ]
    return results, histories, baselines


def summarize(edition, details, histories):
    rows = []
    for detail in details:
        prep, opt = detail["preprocessing"], detail["optimizer"]
        history = histories[f"{prep}--{opt}"]
        epoch = detail["epoch"]
        rows.append({
            "edition": edition, "preprocessing": prep, "optimizer": opt, "role": detail["role"],
            "epoch": epoch, "variant": detail["variant"],
            **{f"{split}_{metric}": detail[split][metric]
               for split in ("train", "validation", "test") for metric in METRICS},
            "train_validation_gap_pp": 100 * (detail["train"]["accuracy"] - detail["validation"]["accuracy"]),
            "train_test_gap_pp": 100 * (detail["train"]["accuracy"] - detail["test"]["accuracy"]),
            "seconds_through_checkpoint": sum(row["seconds"] for row in history[:epoch]),
            "seconds_total": sum(row["seconds"] for row in history),
        })
    return rows


def paired_comparisons(summary):
    indexed = {(row["edition"], row["preprocessing"], row["optimizer"], row["role"]): row for row in summary}
    comparisons = []
    for prep, opt in SCENARIOS:
        for role in ROLES:
            e2, e3 = (indexed[edition, prep, opt, role] for edition in ("E2", "E3"))
            row = {"preprocessing": prep, "optimizer": opt, "role": role,
                   "e2_epoch": e2["epoch"], "e3_epoch": e3["epoch"]}
            for column in (
                *(f"test_{metric}" for metric in METRICS), "train_test_gap_pp", "train_validation_gap_pp",
                "seconds_through_checkpoint", "seconds_total",
            ):
                row[f"e2_{column}"], row[f"e3_{column}"] = e2[column], e3[column]
                if column in {"test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"}:
                    row[f"{column}_delta_pp"] = 100 * (e3[column] - e2[column])
                else:
                    row[f"{column}_delta"] = e3[column] - e2[column]
            comparisons.append(row)
    return comparisons


def factorial(response, factors):
    """Return orthogonal contrasts for complete two-level designs, in percentage points."""
    cells = tuple(product((-1, 1), repeat=len(factors)))
    if set(response) != set(cells):
        raise ValueError("O desenho fatorial contém tratamentos ausentes")
    terms = tuple((term, tuple(factors.index(letter) for letter in term))
                  for term in ("A", "B", "C", "AB", "AC", "BC", "ABC") if set(term) <= set(factors))
    n = len(cells)
    mean = sum(response.values()) * 100 / n
    coefficients = {}
    for name, indices in terms:
        coefficients[name] = sum(
            response[cell] * 100 * prod(cell[index] for index in indices) for cell in cells
        ) / n
    total = sum(value**2 for value in coefficients.values())
    return [{
        "mean_accuracy_percent": mean, "term": term, "coefficient": value, "effect_pp": 2 * value,
        "contribution_percent": 100 * value**2 / total if total else None,
    } for term, value in coefficients.items()]


def factorial_results(summary):
    accuracy = {(row["edition"], row["role"], row["preprocessing"], row["optimizer"]): row["test_accuracy"]
                for row in summary}
    tables = []
    for role in ("epoch_30", "epoch_60"):
        for experiment, levels in DESIGNS.items():
            cells = {}
            for c, edition in zip((-1, 1), ("E2", "E3"), strict=True):
                partial = {}
                for b, prep in zip((-1, 1), levels, strict=True):
                    for a, optimizer in zip((-1, 1), ("sgd", "adam"), strict=True):
                        partial[a, b] = cells[a, b, c] = accuracy[edition, role, prep, optimizer]
                tables.extend({"design": "2²", "edition": edition, "role": role, "experiment": experiment, **row}
                              for row in factorial(partial, "AB"))
            tables.extend({"design": "2³", "edition": "E2 × E3", "role": role, "experiment": experiment, **row}
                          for row in factorial(cells, "ABC"))
    return tables


def _write_csv(path, rows):
    from training.inception_v3_v2_checkpoints import write_text

    columns = dict.fromkeys(key for row in rows for key in row)
    with StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        write_text(path, stream.getvalue())


def _make_figures(output, e2_history, e3_history, e2, e3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay
    from training.inception_v3_v2_report import _save_figure

    figures = []
    for prep, opt in SCENARIOS:
        label = f"{prep}--{opt}"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for history, edition in ((e2_history[label], "E2"), (e3_history[label], "E3")):
            for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Perda", "Acurácia"), strict=True):
                epochs = [row["epoch"] for row in history]
                validation, = ax.plot(epochs, [row[f"validation_{metric}"] for row in history],
                                      label=f"{edition} · validação")
                ax.plot(epochs, [row[f"train_{metric}"] for row in history], "--",
                        color=validation.get_color(), label=f"{edition} · treino")
                ax.set(xlabel="Época", ylabel=title)
                ax.legend()
        path = output.path(f"{label}--validation.png", kind="figures", create_parent=True)
        _save_figure(fig, path)
        figures.append(path)

    for left, right in zip(e2, e3, strict=True):
        keys = ("preprocessing", "optimizer", "role")
        if any(left[key] != right[key] for key in keys):
            raise ValueError("Matrizes de confusão de cenários diferentes")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        counts = [detail["test"]["confusion"] for detail in (left, right)]
        vmax = max(max(row) for matrix in counts for row in matrix)
        for ax, detail, matrix, edition in zip(axes, (left, right), counts, ("E2", "E3"), strict=True):
            ConfusionMatrixDisplay(np.asarray(matrix), display_labels=range(6)).plot(
                ax=ax, colorbar=False, im_kw={"vmin": 0, "vmax": vmax}
            )
            ax.set(title=f"{edition} · época {detail['epoch']}", xlabel="Classe prevista", ylabel="Classe real")
        name = "--".join(left[key] for key in keys)
        path = output.path(f"{name}--confusion.png", kind="figures")
        _save_figure(fig, path)
        figures.append(path)
    return figures


def export_report(output, group, e3, e3_history, selection, selection_sha256):
    from training.inception_v3_v2_checkpoints import _atomic_file, write_text

    e2, e2_history, baselines = historical_results()
    summary = summarize("E2", e2, e2_history) + summarize("E3", e3, e3_history)
    comparisons = paired_comparisons(summary)
    analyses = factorial_results(summary)
    per_class = [
        {"edition": edition, **{key: row[key] for key in ("preprocessing", "optimizer", "role", "epoch")},
         "class": label, **metrics}
        for edition, results in (("E2", e2), ("E3", e3)) for row in results
        for label, metrics in row["test"]["per_class"].items()
    ]
    files = {"metrics": {}, "figures": {}, "configs": {}}
    for name, rows in {
        "summary.csv": summary, "comparisons.csv": comparisons, "factorial.csv": analyses,
        "per_class.csv": per_class, "baselines.csv": baselines,
        **{f"{edition}--{key}--history.csv": rows
           for edition, histories in (("E2", e2_history), ("E3", e3_history)) for key, rows in histories.items()},
    }.items():
        path = output.path(name, kind="metrics", create_parent=True)
        _write_csv(path, rows)
        files["metrics"][name] = path
    for path in _make_figures(output, e2_history, e3_history, e2, e3):
        files["figures"][path.name] = path

    e2_environments = {f"{prep}--{opt}": historical_configuration(prep, opt)["environment"] for prep, opt in SCENARIOS}
    for name, document in {
        "details.json": {"E2": e2, "E3": e3},
        "report.json": {"run_id": group, "split_sha256": SPLIT_SHA256, "selection_sha256": selection_sha256,
                        "batchnorm": "original", "comparisons": comparisons, "factorial": analyses,
                        "e2_training_environments": e2_environments,
                        "e3_training_environments": {f"{row['preprocessing']}--{row['optimizer']}": row["training_environment"]
                                                     for row in selection["scenarios"]}},
    }.items():
        path = output.path(name, kind="metrics")
        write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")
        files["metrics"][name] = path
    files["configs"]["selection.json"] = output.path("selection.json", kind="configs")
    archive = output.path(f"report--{group}.zip", kind="metrics")
    with _atomic_file(archive, "wb") as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as bundle:
            for folder, contents in files.items():
                for name, path in contents.items():
                    target = VERSIONED_REPORTS.relative_to(REPOSITORY_ROOT) / group / folder / name
                    bundle.write(path, target)
    print(f"Relatório e ZIP de resultados leves: {archive}")
