"""Import archived Kaggle results into local MLflow. No training or weight uploads."""

import csv
import hashlib
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
import mlflow
from mlflow.tracking import MlflowClient

from src.evaluation.plot_colorization_losses import RUNS, load_run


OUTPUT = Path("outputs/colorization_l1_vs_mse")
NOTEBOOK = Path("notebooks/colorization-l1-vs-mse.ipynb")
EXPERIMENT = "CUB colorization"


def archived_runs():
    """Keep the three final runs separate from rounded notebook smoke results."""
    for (folder, name, criterion), checkpoint in zip(
        RUNS, ("colorization", "colorization_l1_20ep", "colorization_mse_20ep")
    ):
        source = Path("outputs") / folder
        rows, selected = load_run(source, criterion)
        evaluation = source / "evaluation_metrics.csv"
        with evaluation.open(encoding="utf-8-sig", newline="") as f:
            scores = {r["Metric"]: r["Value"] for r in csv.DictReader(f)}
        if int(scores["Validation Images"]) != 1200:
            raise ValueError(f"Unexpected validation set in {source}")
        final = {"checkpoint_mae": float(scores["MAE"]),
                 "checkpoint_psnr_db": float(scores["PSNR"])}
        files = [source / "training_history.csv", evaluation,
                 OUTPUT / (name.lower().replace(" ", "_") + "_loss.png")]
        yield name, checkpoint, criterion, rows, selected["epoch"], final, files

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    text = "\n".join("".join(o.get("text", [])) for cell in notebook["cells"]
                     for o in cell.get("outputs", []))
    pattern = (r"Epoch \[1/1\] \| Train Loss: ([\d.]+) \| Validation Loss: ([\d.]+)"
               r"(?: \| Validation MAE: ([\d.]+))?[^\n]*\n"
               r"(?:(?!Epoch \[).)*?Results saved in: outputs/(colorization\w*_smoke)")
    matches = re.findall(pattern, text, re.S)
    names = {"colorization_smoke": "Initial L1 smoke",
             "colorization_l1_smoke": "Matched L1 smoke",
             "colorization_mse_smoke": "Matched MSE smoke"}
    if len(matches) != 3 or {m[-1] for m in matches} != set(names):
        raise ValueError("Expected three distinct one-epoch results in the Kaggle notebook")
    for train, val, mae, checkpoint in matches:
        row = {"epoch": 1, "train_loss": float(train), "validation_loss": float(val)}
        if mae:
            row["validation_mae"] = float(mae)
        yield names[checkpoint], checkpoint, ("validation_mae" if mae else "validation_loss"), [row], 1, {}, []


def log_run(client, experiment_id, name, checkpoint, criterion, rows, epoch, final, files):
    smoke = len(rows) == 1
    params = dict(encoder="frozen Phase 1 ResNet-50", optimizer="Adam", learning_rate=0.001,
                  batch_size=8, epochs=len(rows), loss="MSE" if "MSE" in name else "L1",
                  seed=42 if criterion == "validation_mae" else "unreported",
                  selection=criterion, train_images=4794, validation_images=1200,
                  image_size=224, loss_range="[-1,1]", evaluation_range="[0,1]")
    tags = {"origin": "retrospective import", "purpose": "smoke" if smoke else "final",
            "source": (NOTEBOOK if smoke else files[0]).as_posix(),
            "checkpoint_reference": f"outputs/{checkpoint}/best_colorization_model.pth",
            "precision": "rounded notebook output" if smoke else "saved CSV"}
    signature = json.dumps([params, tags, rows, epoch, final], sort_keys=True)
    key = hashlib.sha256(signature.encode()).hexdigest()
    existing = client.search_runs([experiment_id],
                                  f"tags.import_key = '{key}' AND attributes.status = 'FINISHED'")
    if existing:
        run_id = existing[0].info.run_id
    else:
        with mlflow.start_run(run_name=name, tags={**tags, "import_key": key}) as run:
            run_id = run.info.run_id
            mlflow.log_params(params)
            for row in rows:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
            mlflow.log_metrics({"checkpoint_epoch": epoch, **final}, step=epoch)
            for path in files:
                mlflow.log_artifact(str(path))
            if smoke:
                mlflow.log_dict(rows[0], "rounded_notebook_metrics.json")

    # Read back the database, including the full history rather than the last epoch.
    run = client.get_run(run_id)
    history = {k: {m.step: m.value for m in client.get_metric_history(run_id, k)}
               for k in rows[0] if k != "epoch"}
    for k, values in history.items():
        if values != {r["epoch"]: r[k] for r in rows}:
            raise ValueError(f"MLflow history mismatch for {name} / {k}")
    for k, v in {"checkpoint_epoch": epoch, **final}.items():
        if run.data.metrics[k] != v:
            raise ValueError(f"MLflow checkpoint mismatch for {name} / {k}")
    summary = {"name": name, "run_id": run_id, **{k: run.data.tags[k] for k in tags},
               **run.data.params, **{k: run.data.metrics[k] for k in ["checkpoint_epoch", *final]}}
    records = [{"name": name, "epoch": r["epoch"], **{k: h[r["epoch"]] for k, h in history.items()}}
               for r in rows]
    print(f"Verified {name} ({len(records)} steps)  {run_id}")
    return summary, records


def export_figure(summaries):
    """Format the MLflow readback as a compact report table."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axis("off")
    fig.subplots_adjust(left=.03, right=.97, bottom=.03, top=.97)
    ax.text(0, .90, "Colorization experiments", size=18, weight="bold", color="#172E45")
    ax.text(0, .79, "MLflow export from saved Kaggle histories    /    20 epochs per run    /    1,200 validation images",
            size=11, color="#38536A")
    labels = ["Run", "Run ID prefix", "Selection", "Epoch", "MAE", "PSNR (dB)"]
    rows = [[r["name"], r["run_id"][:8], "Val. MAE" if r["selection"] == "validation_mae" else "Val. L1",
             int(r["checkpoint_epoch"]), f"{r['checkpoint_mae']:.6f}", f"{r['checkpoint_psnr_db']:.4f}"]
            for r in summaries if r["purpose"] == "final"]
    table = ax.table(cellText=rows, colLabels=labels, bbox=[0, .19, 1, .54],
                     colWidths=[.20, .18, .16, .11, .17, .18])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#173851" if i == 0 else ("#DDF1ED" if i == 2 else "#EFF4F8"))
        cell.set_text_props(ha="left" if j < 3 else "right", color="white" if not i else "#172E45",
                            weight="bold" if i in (0, 2) else "normal")
    ax.text(0, .07, "The highlighted run had the lowest checkpoint MAE. Three one-epoch smoke tests are excluded.",
            size=10.5, color="#38536A")
    fig.savefig(OUTPUT / "mlflow_comparison.png", dpi=200)
    plt.close(fig)


def main():
    runs = list(archived_runs())
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    summaries, histories = [], []
    for data in runs:
        summary, records = log_run(client, experiment.experiment_id, *data)
        summaries.append(summary)
        histories.extend(records)
    for filename, rows in [("mlflow_runs.csv", summaries), ("mlflow_epochs.csv", histories)]:
        fields = (list(summaries[0]) if rows is summaries else
                  ["name", "epoch", "train_loss", "validation_loss", "validation_mae"])
        with (OUTPUT / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    export_figure(summaries)


if __name__ == "__main__":
    main()
