"""Offline integration tests for the unified CLI: python -B -m unittest test_integration -v.

No dataset or pretrained-weight downloads: models are randomly initialised and
delegated scripts are intercepted.
"""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import main as cli
from src.main import config_to_flags, main


def run_quietly(args):
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
        main(args)
    return stdout.getvalue()


class CapturedRun:
    """Replaces runpy.run_module and records (module, argv)."""

    def __init__(self):
        self.calls = []

    def __call__(self, name, run_name):
        self.calls.append((name, sys.argv[1:]))


class ConfigTests(unittest.TestCase):
    def test_config_to_flags(self):
        flags = config_to_flags({"learning_rate": 0.001, "select_by_mae": True, "seed": None, "augment": False, "loss": "l1"})
        self.assertEqual(flags, ["--learning-rate", "0.001", "--select-by-mae", "--loss", "l1"])
        with self.assertRaises(ValueError):
            config_to_flags({"layers": [1, 2]})

    def test_shipped_configs_parse(self):
        for name in ("colorization.yaml", "colorization_eval.yaml", "captioning.yaml"):
            config = cli.load_config(Path("configs") / name)
            self.assertIn("output_dir", config)
            config_to_flags(config)


class RoutingTests(unittest.TestCase):
    def route(self, args):
        captured = CapturedRun()
        with patch("src.main.runpy.run_module", side_effect=captured):
            main(args)
        self.assertEqual(len(captured.calls), 1)
        return captured.calls[0]

    def test_colorization_train_expands_config_and_cli_flags_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "c.yaml"
            config.write_text("epochs: 20\nloss: l1\nselect_by_mae: true\n")
            module, argv = self.route(["train", "--task", "colorization", "--config", str(config), "--epochs", "1"])
        self.assertEqual(module, "src.train_colorization")
        self.assertEqual(argv, ["--epochs", "20", "--loss", "l1", "--select-by-mae", "--epochs", "1"])

    def test_evaluate_routes(self):
        self.assertEqual(self.route(["evaluate", "--task", "colorization", "--batch-size", "4"]),
                         ("src.evaluate_colorization", ["--batch-size", "4"]))
        self.assertEqual(self.route(["evaluate", "--task", "classification"])[0], "src.evaluation.evaluate")
        self.assertEqual(self.route(["evaluate", "--task", "classification", "--model", "transfer"])[0],
                         "src.training.compare_models")

    def test_model_flag_only_for_classification(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            main(["train", "--task", "colorization", "--model", "scratch"])
        self.assertIn("classification only", stderr.getvalue())

    def test_caption_activates_once_modules_exist(self):
        with patch("src.main.module_available", return_value=True):
            module, argv = self.route(["train", "--task", "caption", "--config", "configs/captioning.yaml"])
        self.assertEqual(module, "src.training.train_captioning")
        self.assertEqual(len(argv), 2)
        self.assertEqual(argv[0], "--config")
        self.assertEqual(argv[1].replace(chr(92), "/"), "configs/captioning.yaml")

    def test_caption_predict_uses_contract(self):
        fake = type(sys)("src.inference.captioning")
        fake.generate_caption = lambda image, checkpoint, device="auto": {"task": "caption", "caption": "a small bird"}
        with patch.dict(sys.modules, {"src.inference.captioning": fake}), patch("src.main.module_available", return_value=True):
            out = run_quietly(["predict", "--task", "caption", "--image", "x.jpg", "--checkpoint", "y.pth"])
        self.assertEqual(json.loads(out)["caption"], "a small bird")

    def test_colorization_predict_requires_output(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            main(["predict", "--task", "colorization", "--image", "x.jpg", "--checkpoint", "y.pth"])
        self.assertIn("requires --output", stderr.getvalue())


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "PyTorch unavailable")
class ColorizationInferenceTests(unittest.TestCase):
    def test_end_to_end_colorize(self):
        import torch
        from PIL import Image
        from src.models.colorization import ColorizationModel
        from src.models.transfer_cnn import TransferCNN
        torch.manual_seed(0)
        torch.set_num_threads(2)
        encoder = TransferCNN(2, backbone="resnet50", pretrained=False, strategy="frozen")
        model = ColorizationModel(encoder.features)
        config = {"num_classes": 2, "backbone": "resnet50", "strategy": "frozen", "dropout": 0.4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save({"epoch": 3, "model_state_dict": model.state_dict(), "config": config},
                       root / "best_colorization_model.pth")
            Image.new("RGB", (90, 60), (120, 80, 40)).save(root / "bird.png")
            out = root / "colorized.png"
            with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("must not download")):
                result = json.loads(run_quietly(["predict", "--task", "colorization", "--image", str(root / "bird.png"),
                                                 "--checkpoint", str(root), "--output", str(out), "--device", "cpu"]))
            self.assertEqual(result["checkpoint_epoch"], 3)
            with Image.open(out) as image:
                self.assertEqual((image.mode, image.size), ("RGB", (224, 224)))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["predict", "--task", "colorization", "--image", str(root / "bird.png"),
                      "--checkpoint", str(root), "--output", str(out)])


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_from_saved_outputs(self):
        from src.benchmark import write_benchmark
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            (root / "comparison").mkdir(parents=True)
            (root / "comparison" / "comparison_table.csv").write_text(
                "run,model,val_top1,val_top5,val_macro_f1\nfinetune,resnet50 (finetune),74.33,92.5,73.98\n")
            (root / "captioning").mkdir()
            (root / "captioning" / "evaluation_metrics.json").write_text(
                json.dumps({"model": "ResNet-50 + LSTM", "bleu4": 0.2, "rouge_l": 0.45, "split": "val"}))
            markdown = write_benchmark(Path(tmp) / "bench", results_root=root)
            self.assertIn("74.33", markdown)
            self.assertIn("| Ours | — | not available yet", markdown)  # no colorization outputs given
            with (Path(tmp) / "bench" / "benchmark.csv").open() as file:
                rows = list(csv.DictReader(file))
            caption = [r for r in rows if r["task"] == "caption" and r["origin"] == "ours"]
            self.assertEqual(sorted(float(r["value"]) for r in caption), [20.0, 45.0])

    def test_benchmark_on_repository_outputs(self):
        from src.benchmark import collect
        ours, published = collect("outputs")
        tasks = {row[0] for row in ours}
        self.assertTrue({"classification", "colorization"} <= tasks)
        self.assertTrue(published)


if __name__ == "__main__":
    unittest.main()
