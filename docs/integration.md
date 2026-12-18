# Integration: one CLI for all three tasks

Every task is reached through `python -m src.main`. The CLI does not reimplement
training or evaluation; it runs each task's own script, so any option that
script accepts can be added to the command and is passed through unchanged.

| Command | classification | colorization | caption |
|---|---|---|---|
| `train` | `src.training.train` (scratch) / `src.training.train_transfer` (transfer) | `src.train_colorization` | `src.training.train_captioning` |
| `evaluate` | `src.evaluation.evaluate` (scratch) / `src.training.compare_models` (transfer) | `src.evaluate_colorization` | `src.evaluation.evaluate_captioning` |
| `predict` | `src.inference.classification.predict` | `src.inference.colorization.colorize` | `src.inference.captioning.generate_caption` |
| `benchmark` | all tasks: `src.benchmark.write_benchmark` | | |

## Commands

The classification commands in `README.md` (`python -m src.cli ...`) keep working unchanged.
`src.main` adds colorization, captioning, `evaluate` and `benchmark` on top of them.

```bash
# Classification
python -m src.main train    --task classification --model transfer --config configs/transfer_finetune.json --output-dir outputs/my_finetune
python -m src.main evaluate --task classification --checkpoint outputs/scratch_cnn_v2/best_model.pth --output-dir outputs/evaluation/scratch_cnn
python -m src.main predict  --task classification --image path/to/bird.jpg --checkpoint outputs/transfer_resnet50_finetune

# Colorization (Phase 1 ResNet-50 encoder + U-Net decoder)
# Skip training if you downloaded the selected checkpoint
python -m src.main train    --task colorization --config configs/colorization.yaml
python -m src.main evaluate --task colorization --config configs/colorization_eval.yaml
python -m src.main predict  --task colorization --image path/to/bird.jpg --checkpoint outputs/colorization_l1_20ep --output colorized.png

# Captioning (active once the modules below are merged)
# Fresh LSTM training only, with min_word_freq 5
python -m src.data.build_vocabulary --output outputs/captioning/vocab.json
# For inference, use the exact vocab.json shipped with best_caption_model.pth
python -m src.main train    --task caption --config configs/captioning.yaml

# Our results vs published results -> outputs/benchmark/benchmark.md
python -m src.main benchmark
```

Colorization training needs the fine-tuned classification run (`model_config.json` + `best_model.pth`)
as its encoder. Colorization prediction needs only the colorization checkpoint, which stores the
encoder configuration, and writes a 224 x 224 RGB image.

Install dependencies with `python -m pip install -r requirements.txt` after installing PyTorch for your hardware.

## Configuration files

`--config` accepts YAML or JSON. Explicit flags on the command line always win.

* Classification training and captioning receive the file itself (`--config path`).
* Colorization and classification evaluation scripts only take flags, so the CLI
  turns each key into a flag: `learning_rate: 0.001` becomes `--learning-rate 0.001`,
  `select_by_mae: true` becomes `--select-by-mae`, and `false`/empty values are dropped.

Ready-made files: `configs/colorization.yaml`, `configs/colorization_eval.yaml`,
`configs/captioning.yaml` (template), plus the existing classification configs.

## Contract for the captioning modules (members 3 and 4)

The CLI already routes `--task caption`; it reports "not implemented yet" until
these modules exist. Adding them is all that is needed, with no CLI changes.

1. `src/training/train_captioning.py` — runnable as `__main__`, uses `argparse`,
   accepts `--config <yaml>` plus overrides such as `--epochs`, `--batch-size`,
   `--output-dir`. Writes into `output_dir`: `best_caption_model.pth`,
   `vocab.json`, `training_history.csv`.
2. `src/evaluation/evaluate_captioning.py` — runnable as `__main__`, accepts
   `--checkpoint` and `--output-dir`, and writes
   `outputs/captioning/evaluation_metrics.json`:

   ```json
   {"model": "ResNet-50 + LSTM", "split": "shared validation split (1,200)",
    "bleu4": 0.21, "rouge_l": 0.45}
   ```

   Scores may be on a 0–1 or 0–100 scale; `benchmark` normalises to 0–100.
3. `src/inference/captioning.py` — exposes
   `generate_caption(image_path, checkpoint_path, device="auto") -> dict`
   returning at least `{"task": "caption", "image": ..., "caption": "..."}`.
   Raise `ValueError` with a clear message for a missing image or checkpoint;
   the CLI turns it into a clean error.

Use the shared split in `data/splits/cub_classification_split.csv` and the
captions in `data/processed/captions_official_train.jsonl`, so every task is
evaluated on the same 1,200 validation images.

## Reproducibility

* Every training config sets `seed: 42`; pass `--seed` to override.
* The shared split CSV is committed; never regenerate it per model.
* `requirements.txt` lists the packages the code imports, with minimum versions.
  After setting up an environment, record it with
  `python -m pip freeze > environment-freeze.txt` and keep it with your results.
* Checkpoints (`*.pth`) are git-ignored. Keep each run's checkpoint together with
  its `model_config.json`, config file and history CSV.

## Tests

```bash
python -B -m unittest discover -s tests -p "test_integration.py" -v
```

The tests run offline in seconds. They use tiny randomly initialised models and
never download weights or the dataset.
