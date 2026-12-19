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
        self.assertEqual(config_to_flags({"methods": ["greedy", "beam3"], "empty": []}),
                         ["--methods", "greedy", "beam3"])
        with self.assertRaises(ValueError):
            config_to_flags({"layers": [[1, 2]]})
        with self.assertRaises(ValueError):
            config_to_flags({"optimizer": {"name": "adam"}})

    def test_shipped_configs_parse(self):
        for name in ("colorization.yaml", "colorization_eval.yaml", "captioning.yaml", "captioning_eval.yaml"):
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
            self.assertEqual((module, argv),("src.training.train_captioning", ["--config", str(Path("configs") / "captioning.yaml")]),)


    def test_caption_evaluate_expands_config(self):
        with patch("src.main.module_available", return_value=True):
            module, argv = self.route(["evaluate", "--task", "caption", "--config", "configs/captioning_eval.yaml",
                                       "--limit", "8"])
        self.assertEqual(module, "src.evaluation.evaluate_captioning")
        self.assertEqual(argv[:2], ["--checkpoint", "outputs/captioning/best_caption_model.pth"])
        self.assertIn("--methods", argv)
        self.assertEqual(argv[-2:], ["--limit", "8"])

    def test_caption_predict_uses_contract(self):
        calls = []

        def fake_generate(image, checkpoint, device="auto", method="greedy", beam_size=3):
            calls.append((Path(checkpoint), method, beam_size))
            return {"task": "caption", "caption": "a small bird"}

        fake = type(sys)("src.inference.captioning")
        fake.generate_caption = fake_generate
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"src.inference.captioning": fake}), \
                patch("src.main.module_available", return_value=True):
            out = run_quietly(["predict", "--task", "caption", "--image", "x.jpg", "--checkpoint", tmp])
            run_quietly(["predict", "--task", "caption", "--image", "x.jpg", "--checkpoint", "y.pth",
                         "--decoding", "greedy"])
            run_dir = Path(tmp)
        result = json.loads(out)
        self.assertEqual((result["caption"], result["decoding"]), ("a small bird", "beam3"))
        self.assertEqual(calls[0], (run_dir / "best_caption_model.pth", "beam", 3))
        self.assertEqual(calls[1], (Path("y.pth"), "greedy", 1))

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


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "PyTorch unavailable")
class CaptionInferenceTests(unittest.TestCase):
    """Member 3's vocabulary and decoder behind the shared ResNet-50 encoder, through the CLI."""

    def test_caption_prediction_matches_padded_validation_input(self):
        import torch
        from PIL import Image
        from src.data.caption_loaders import build_caption_transform
        from src.inference.captioning import build_image_transform
        from src.models.transfer_cnn import IMAGENET_MEAN, IMAGENET_STD

        padding = (127 / 255 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
        for size, mode in [((50, 100), "RGB"), ((100, 50), "L")]:
            with self.subTest(size=size, mode=mode):
                image = Image.new(mode, size, "white")
                actual = build_image_transform()(image)
                self.assertEqual(tuple(actual.shape), (3, 224, 224))
                torch.testing.assert_close(actual, build_caption_transform()(image), rtol=0, atol=0)
                torch.testing.assert_close(actual[:, 0, 0], padding)
                self.assertTrue(torch.all(actual[:, 112, 112] > 0))

    def test_end_to_end_caption(self):
        import torch
        from PIL import Image
        from src.data.vocabulary import Vocabulary
        from src.models.caption_decoder import CaptionDecoder
        from src.models.transfer_cnn import TransferCNN
        torch.manual_seed(0)
        torch.set_num_threads(2)
        config = {"num_classes": 2, "backbone": "resnet50", "strategy": "frozen", "dropout": 0.4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder_dir, run_dir = root / "transfer_resnet50_finetune", root / "captioning"
            encoder_dir.mkdir()
            run_dir.mkdir()
            encoder = TransferCNN(2, backbone="resnet50", pretrained=False, strategy="frozen")
            torch.save({"model_state_dict": encoder.state_dict()}, encoder_dir / "best_model.pth")
            (encoder_dir / "model_config.json").write_text(json.dumps(config))
            vocab = Vocabulary(min_freq=1)
            vocab.build(["a small bird with a red crown", "this bird has a short beak"])
            vocab.save(run_dir / "vocab.json")
            decoder_config = {"vocab_size": len(vocab), "feature_dim": 2048, "embed_dim": 16, "hidden_dim": 32,
                              "pad_idx": vocab.pad_idx, "dropout": 0.0}
            decoder = CaptionDecoder(**decoder_config)
            torch.save({"decoder_state_dict": decoder.state_dict(), "decoder_config": decoder_config,
                        "encoder_dir": str(encoder_dir), "config": {"max_caption_length": 6}},
                       run_dir / "best_caption_model.pth")
            Image.new("RGB", (90, 60), (120, 80, 40)).save(root / "bird.png")
            for decoding in ("greedy", "beam3"):
                with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("must not download")):
                    result = json.loads(run_quietly(["predict", "--task", "caption", "--image", str(root / "bird.png"),
                                                     "--checkpoint", str(run_dir), "--device", "cpu",
                                                     "--decoding", decoding]))
                self.assertEqual((result["task"], result["decoding"]), ("caption", decoding))
                self.assertIsInstance(result["caption"], str)
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                main(["predict", "--task", "caption", "--image", str(root / "missing.png"),
                      "--checkpoint", str(run_dir), "--device", "cpu"])
            self.assertIn("Image not found", stderr.getvalue())


class BenchmarkTests(unittest.TestCase):
    def test_official_metrics_exclude_previews(self):
        from src.benchmark import official_results
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "captioning/test/evaluation_metrics.json"
            path.parent.mkdir(parents=True)
            for count in (5, 5794):
                path.write_text(json.dumps(dict(model="LSTM", split="test", num_images=count,
                                                best_method="beam3", bleu4=0.65, rouge_l=0.75)))
                rows = official_results(root)
                self.assertEqual([r[3] for r in rows], [] if count == 5 else [65, 75])

    def test_official_exports_cover_all_tasks(self):
        from src.benchmark import official_results
        rows = official_results(Path("outputs"))
        self.assertEqual({task: sum(r[0] == task for r in rows)
                          for task in ("classification", "colorization", "caption")},
                         {"classification": 9, "colorization": 6, "caption": 2})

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

    def test_benchmark_reports_every_decoding_method(self):
        from src.benchmark import caption_results
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "captioning").mkdir()
            (root / "captioning" / "evaluation_metrics.json").write_text(json.dumps({
                "model": "ResNet50-LSTM", "split": "validation", "best_method": "beam3", "bleu4": 0.65, "rouge_l": 0.74,
                "experiments": [{"method": "greedy", "bleu4": 0.5, "rouge_l": 0.63},
                                {"method": "beam3", "bleu4": 0.65, "rouge_l": 0.74}]}))
            rows = caption_results(root)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row[4] for row in rows}, {"shared validation split (1,200)"})
        self.assertIn("Ours: ResNet50-LSTM, beam search, k=3", {row[2] for row in rows})

    def test_benchmark_on_repository_outputs(self):
        from src.benchmark import collect
        ours, published = collect("outputs")
        tasks = {row[0] for row in ours}
        self.assertTrue({"classification", "colorization", "caption"} <= tasks)
        self.assertTrue(published)


if __name__ == "__main__":
    unittest.main()
