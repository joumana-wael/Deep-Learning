"""Collect saved metrics for every task and compare them with published results.

    python -m src.main benchmark --output-dir outputs/benchmark

Reads only files already written by the task scripts; it never trains or
downloads anything. Missing results are reported as "not available" instead of
failing, so the table can be regenerated as each task lands.

Keep official test results separate from validation and published results.
"""

import csv
import json
from pathlib import Path

PUBLISHED = [
    # task, metric, method, value, evaluation set, source
    ("classification", "top1", "ResNet-50 fine-tuned", 84.5,
     "CUB-200-2011 official test", "DAF-NET baseline table, arXiv:2001.02219"),
    ("classification", "top1", "ResNet-50 fine-tuned", 81.7,
     "CUB-200-2011 official test", "ICASC Table 7, arXiv:1811.07484"),
    ("classification", "top1", "ResNet-50 + SCI + CCI (CIN)", 87.5,
     "CUB-200-2011 official test", "Channel Interaction Networks, arXiv:2003.05235"),
    ("colorization", "psnr", "Zhang et al. 2016", 22.04,
     "ImageNet val, 1,000 images", "ChromaGAN Table 2, arXiv:1907.09837"),
    ("colorization", "psnr", "Iizuka et al. 2016", 23.69,
     "ImageNet val, 1,000 images", "ChromaGAN Table 2, arXiv:1907.09837"),
    ("colorization", "psnr", "Larsson et al. 2016", 24.93,
     "ImageNet val, 1,000 images", "ChromaGAN Table 2, arXiv:1907.09837"),
    ("colorization", "psnr", "ChromaGAN", 24.98,
     "ImageNet val, 1,000 images", "ChromaGAN Table 2, arXiv:1907.09837"),
    ("caption", "bleu4", "Captioner trained on CUB only", 42.1,
     "CUB-200 test", "Show, Adapt and Tell supplement (Chen et al. 2017)"),
    ("caption", "rouge_l", "Captioner trained on CUB only", 59.6,
     "CUB-200 test", "Show, Adapt and Tell supplement (Chen et al. 2017)"),
    ("caption", "bleu4", "MSCOCO pre-trained, fine-tuned on CUB", 59.0,
     "CUB-200 test", "Show, Adapt and Tell supplement (Chen et al. 2017)"),
    ("caption", "rouge_l", "MSCOCO pre-trained, fine-tuned on CUB", 69.7,
     "CUB-200 test", "Show, Adapt and Tell supplement (Chen et al. 2017)"),
]

METRIC_LABELS = {"top1": "Top-1 accuracy (%)", "top5": "Top-5 accuracy (%)", "macro_f1": "Macro F1 (%)",
                 "psnr": "PSNR (dB)", "mae": "MAE [0,1]", "bleu4": "BLEU-4", "rouge_l": "ROUGE-L"}


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def classification_results(root):
    rows = []
    table = root / "comparison" / "comparison_table.csv"
    if table.is_file():
        with table.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                for metric, column in (("top1", "val_top1"), ("top5", "val_top5"), ("macro_f1", "val_macro_f1")):
                    value = _float(row.get(column))
                    if value is not None:
                        rows.append(("classification", metric, f"Ours: {row['run']} ({row.get('model', '')})", value,
                                     "shared validation split (1,200)", table.as_posix()))
    return rows


def colorization_results(root):
    rows = []
    comparison = root / "colorization_l1_vs_mse" / "l1_vs_mse_metrics.csv"
    single = root / "colorization" / "evaluation_metrics.csv"
    if comparison.is_file():
        with comparison.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                for metric, column in (("psnr", "PSNR (dB)"), ("mae", "Validation MAE")):
                    value = _float(row.get(column))
                    if value is not None:
                        rows.append(("colorization", metric, f"Ours: {row['Method']}", value,
                                     "shared validation split (1,200)", comparison.as_posix()))
    elif single.is_file():
        with single.open(encoding="utf-8") as file:
            metrics = {row["Metric"]: row["Value"] for row in csv.DictReader(file)}
        for metric, key in (("psnr", "PSNR"), ("mae", "MAE")):
            if _float(metrics.get(key)) is not None:
                rows.append(("colorization", metric, "Ours: U-Net decoder", float(metrics[key]),
                             "shared validation split (1,200)", single.as_posix()))
    return rows


VALIDATION_SPLIT = "shared validation split (1,200)"
DECODING_LABELS = {"greedy": "greedy", "beam3": "beam search, k=3", "beam5": "beam search, k=5"}


def _caption_split(data):
    """Our caption scores use the shared validation split; older files only say 'validation'."""
    split = str(data.get("split", "")).strip()
    if not split or split.lower() in ("validation", "val"):
        return VALIDATION_SPLIT
    return split


def _caption_rows(model, method, entry, split, path):
    rows = []
    label = f"Ours: {model}" + (f", {DECODING_LABELS.get(method, method)}" if method else "")
    for metric in ("bleu4", "rouge_l"):
        value = _float(entry.get(metric))
        if value is not None:
            value = value * 100 if value <= 1 else value  # report on the 0-100 scale used in papers
            rows.append(("caption", metric, label, value, split, path.as_posix()))
    return rows


def caption_results(root):
    """Reads outputs/captioning/evaluation_metrics.json.

    Minimal form: {"bleu4": .., "rouge_l": .., "split": ..}. When the file also
    lists "experiments" (one entry per decoding method), every method is reported.
    """
    path = root / "captioning" / "evaluation_metrics.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    model = data.get("model", "caption decoder")
    split = _caption_split(data)
    experiments = [e for e in data.get("experiments", []) if isinstance(e, dict)]
    if not experiments:
        return _caption_rows(model, data.get("best_method"), data, split, path)
    rows = []
    for entry in experiments:
        rows += _caption_rows(model, entry.get("method"), entry, split, path)
    return rows


TEST_SPLIT = "CUB official test (5,794)"


def official_results(root):
    """Load only complete official evaluations, excluding previews."""
    rows = []
    tables = [
        ("classification", root / "test_evaluation/test_results.csv", "name",
         "images", {"top1": "top1", "top5": "top5", "macro_f1": "macro_f1"}),
    ]
    for task, path, name, count, columns in tables:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row.get(count) != "5794" or row.get("split", "test") != "test":
                    continue
                for metric, key in columns.items():
                    rows.append((task, metric, f"Ours: {row[name]}", float(row[key]),
                                 TEST_SPLIT, path.as_posix()))
    for method, folder in [
        ("Grayscale copy", "colorization/test/grayscale_baseline"),
        ("L1", "colorization_l1_vs_mse/l1/test"),
        ("MSE", "colorization_l1_vs_mse/mse/test"),
    ]:
        path = root / folder / "evaluation_metrics.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as stream:
            scores = {r["Metric"]: r["Value"] for r in csv.DictReader(stream)}
        if scores.get("Test Images") == "5794":
            for metric in ("mae", "psnr"):
                rows.append(("colorization", metric, f"Ours: {method}", float(scores[metric.upper()]),
                             TEST_SPLIT, path.as_posix()))
    path = root / "captioning/test/evaluation_metrics.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("split") == "test" and data.get("num_images") == 5794:
            for entry in data.get("experiments") or [data]:
                if entry.get("num_images", 5794) == 5794:
                    rows.extend(_caption_rows(data["model"], entry.get("method", data.get("best_method")),
                                              entry, TEST_SPLIT, path))
    return rows


def collect(root="outputs"):
    root = Path(root)
    ours = classification_results(root) + colorization_results(root) + caption_results(root)
    return official_results(root) + ours, list(PUBLISHED)


def to_markdown(ours, published):
    lines = ["# Benchmark: our results vs published results", "",
             "We selected models on 1,200 validation images and evaluated them on 5,794 official CUB test images. "
             "Classification training protocols vary. Published colorization scores use ImageNet and per-image "
             "PSNR, while ours pool RGB errors including padding. Caption scores use corpus BLEU-4 and the mean "
             "of the best ROUGE-L F1 across ten references per image, scaled to 100. Published protocols differ.", ""]
    for task in ("classification", "colorization", "caption"):
        lines += [f"## {task.capitalize()}", "", "| Method | Metric | Value | Evaluated on | Source |", "|---|---|---:|---|---|"]
        task_rows = [r for r in ours if r[0] == task] + [r for r in published if r[0] == task]
        if not any(r[0] == task for r in ours):
            lines.append(f"| Ours | — | not available yet | — | run the {task} evaluation first |")
        for _, metric, method, value, split, source in task_rows:
            shown = format(value, {"mae": ".6f", "psnr": ".4f"}.get(metric, ".2f"))
            lines.append(f"| {method} | {METRIC_LABELS[metric]} | {shown} | {split} | {source} |")
        lines.append("")
    return "\n".join(lines)


def write_benchmark(output_dir="outputs/benchmark", results_root="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ours, published = collect(results_root)
    with (output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["task", "metric", "method", "value", "evaluated_on", "source", "origin"])
        writer.writerows([[*row, "ours"] for row in ours] + [[*row, "published"] for row in published])
    markdown = to_markdown(ours, published)
    (output_dir / "benchmark.md").write_text(markdown + "\n", encoding="utf-8")
    return markdown
