"""Unified Milestone 2 entry point (classification, colorization, captioning, benchmark).

    python -m src.main train     --task {classification,colorization,caption} [...]
    python -m src.main evaluate  --task {classification,colorization,caption} [...]
    python -m src.main predict   --task {classification,colorization,caption} [...]
    python -m src.main benchmark [...]

Training and evaluation delegate to each task's own script, so every option of
that script can be passed through (e.g. --epochs, --batch-size). See
docs/integration.md for the module contract each task must follow.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import runpy
import sys

TASKS = ("classification", "colorization", "caption")

# (command, task, model) -> (module run as __main__, how --config is handled)
#   "forward": the module accepts --config itself
#   "expand":  the CLI reads the YAML/JSON file and turns its keys into flags
RUNNERS = {
    ("train", "classification", "scratch"): ("src.training.train", "forward"),
    ("train", "classification", "transfer"): ("src.training.train_transfer", "forward"),
    ("train", "colorization", None): ("src.train_colorization", "expand"),
    ("train", "caption", None): ("src.training.train_captioning", "forward"),
    ("evaluate", "classification", "scratch"): ("src.evaluation.evaluate", "expand"),
    ("evaluate", "classification", "transfer"): ("src.training.compare_models", "expand"),
    ("evaluate", "colorization", None): ("src.evaluate_colorization", "expand"),
    ("evaluate", "caption", None): ("src.evaluation.evaluate_captioning", "expand"),
}

CAPTION_INFERENCE = "src.inference.captioning"
CAPTION_CHECKPOINT = "best_caption_model.pth"

# --decoding value -> (method, beam_size) understood by src.inference.captioning
CAPTION_DECODING = {"greedy": ("greedy", 1), "beam3": ("beam", 3), "beam5": ("beam", 5)}


def load_config(path):
    """Read a flat YAML or JSON mapping."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping of option names to values: {path}")
    return data


def config_to_flags(config):
    """{'learning_rate': 0.001, 'select_by_mae': True, 'methods': ['greedy', 'beam3']}
    -> ['--learning-rate', '0.001', '--select-by-mae', '--methods', 'greedy', 'beam3']."""
    flags = []
    for key, value in config.items():
        if isinstance(value, dict):
            raise ValueError(f"Nested option '{key}' cannot be passed as a command-line flag.")
        flag = "--" + str(key).replace("_", "-")
        if isinstance(value, list):
            if any(isinstance(item, (dict, list)) for item in value):
                raise ValueError(f"Nested option '{key}' cannot be passed as a command-line flag.")
            if value:
                flags += [flag, *map(str, value)]
        elif value is True:
            flags.append(flag)
        elif value is False or value is None:
            continue
        else:
            flags += [flag, str(value)]
    return flags


def module_available(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def not_merged(parser, task, module):
    parser.error(
        f"{task} is not implemented yet: expected module {module} was not found. "
        "See docs/integration.md for the interface it must provide."
    )


def run_module(module, forwarded):
    previous = sys.argv
    try:
        sys.argv = [module, *forwarded]
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = previous


def build_parser():
    parser = argparse.ArgumentParser(description="Bird project CLI: classification, colorization and captioning.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    forward_note = "Additional arguments are forwarded to the task's own script (e.g. --epochs, --batch-size)."

    for name in ("train", "evaluate"):
        sub = commands.add_parser(name, allow_abbrev=False, epilog=forward_note)
        sub.add_argument("--task", required=True, choices=TASKS)
        sub.add_argument("--model", choices=("scratch", "transfer"), default=None,
                         help="Classification only (default: scratch for training, scratch for evaluation).")
        sub.add_argument("--config", type=Path, help="YAML/JSON options file; explicit flags override it.")

    sub = commands.add_parser("predict", allow_abbrev=False)
    sub.add_argument("--task", required=True, choices=TASKS)
    sub.add_argument("--image", type=Path)
    sub.add_argument("--checkpoint", type=Path, help="Checkpoint file or run directory.")
    sub.add_argument("--model", choices=("auto", "scratch", "transfer"), default="auto", help="Classification only.")
    sub.add_argument("--class-names", type=Path, help="Optional JSON list in training class-index order (scratch only).")
    sub.add_argument("--encoder-config", type=Path, help="Colorization only: model_config.json if the checkpoint lacks one.")
    sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sub.add_argument("--top-k", type=int, default=5)
    sub.add_argument("--decoding", choices=tuple(CAPTION_DECODING), default="beam3",
                     help="Caption only: decoding strategy (default beam3, the best on validation).")
    sub.add_argument("--output", type=Path,
                     help="Classification/caption: also write the JSON here. Colorization: path of the colorized image (required).")

    sub = commands.add_parser("benchmark", allow_abbrev=False,
                              help="Collect saved metrics for all tasks and compare them with published results.")
    sub.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    return parser


def run_delegated(parser, args, extra):
    model = args.model
    if args.task == "classification":
        model = model or "scratch"
    elif model is not None:
        parser.error(f"--model applies to classification only, not {args.task}")
    module, config_mode = RUNNERS[(args.command, args.task, model)]
    if not module_available(module):
        not_merged(parser, args.task, module)

    forwarded = []
    if args.config is not None:
        if not args.config.is_file():
            raise ValueError(f"Configuration not found: {args.config}")
        forwarded = ["--config", str(args.config)] if config_mode == "forward" else config_to_flags(load_config(args.config))
    run_module(module, forwarded + extra)


def resolve_caption_checkpoint(path):
    """Accept the run directory (e.g. outputs/captioning) or the .pth file itself."""
    path = Path(path)
    return path / CAPTION_CHECKPOINT if path.is_dir() else path


def run_predict(parser, args):
    if args.image is None or args.checkpoint is None:
        parser.error(f"{args.task} prediction requires --image and --checkpoint")
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new path")

    if args.task == "classification":
        if args.top_k <= 0:
            parser.error("--top-k must be positive")
        from src.inference.classification import predict
        result = predict(args.image, args.checkpoint, args.model, args.device, args.top_k, args.class_names)
    elif args.task == "colorization":
        if args.output is None:
            parser.error("colorization prediction requires --output for the colorized image (e.g. out.png)")
        from src.inference.colorization import colorize
        result = colorize(args.image, args.checkpoint, args.output, args.device, encoder_config_path=args.encoder_config)
        print(json.dumps(result, indent=2))
        return
    else:
        if not module_available(CAPTION_INFERENCE):
            not_merged(parser, "caption", CAPTION_INFERENCE)
        from src.inference.captioning import generate_caption
        method, beam_size = CAPTION_DECODING[args.decoding]
        result = generate_caption(args.image, resolve_caption_checkpoint(args.checkpoint),
                                  device=args.device, method=method, beam_size=beam_size)
        result["decoding"] = args.decoding

    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(payload + "\n")
    print(payload)


def main(argv=None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    try:
        if args.command in ("train", "evaluate"):
            run_delegated(parser, args, extra)
            return
        if extra:
            parser.error("unrecognized arguments: " + " ".join(extra))
        if args.command == "predict":
            run_predict(parser, args)
        else:
            from src.benchmark import write_benchmark
            print(write_benchmark(args.output_dir))
    except ImportError as error:
        parser.error(f"Missing or incompatible dependency: {error}. See README.md for requirements.")
    except (ValueError, OSError, KeyError, RuntimeError, pickle.UnpicklingError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
