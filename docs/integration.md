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

# Captioning (frozen Phase 1 ResNet-50 encoder + LSTM decoder)
# Fresh LSTM training only, with min_word_freq 5
python -m src.data.build_vocabulary
python -m src.main train --task caption --config configs/captioning.yaml --output-dir outputs/captioning_new
python -m src.main evaluate --task caption --config configs/captioning_eval.yaml --checkpoint outputs/captioning_new/best_caption_model.pth --output-dir outputs/captioning_new
# Evaluate the downloaded model separately from archived results
python -m src.main evaluate --task caption --config configs/captioning_eval.yaml --output-dir outputs/caption_check
# For inference, use the exact vocab.json shipped with best_caption_model.pth
python -m src.main predict  --task caption --image path/to/bird.jpg --checkpoint outputs/captioning
python -m src.main predict  --task caption --image path/to/bird.jpg --checkpoint outputs/captioning --decoding greedy

# Our results vs published results -> outputs/benchmark/benchmark.md
python -m src.main benchmark
```

Colorization training needs the fine-tuned classification run (`model_config.json` + `best_model.pth`)
as its encoder. Colorization prediction needs only the colorization checkpoint, which stores the
encoder configuration, and writes a 224 x 224 RGB image.

The vocabulary builder writes `data/processed/vocabulary.json`. Training reads it and saves
`vocab.json` in the new run folder. Skip both steps for downloaded weights. Evaluation takes
a checkpoint file. Prediction and evaluation share aspect-preserving resize, gray padding
to 224 × 224 and ImageNet normalization.

Caption prediction needs `best_caption_model.pth` and its `vocab.json` in the same folder, plus the
fine-tuned encoder in `outputs/transfer_resnet50_finetune/`. `--checkpoint` takes the folder or the
`.pth` file. `--decoding` chooses `greedy`, `beam3` (default, best BLEU-4 on validation) or `beam5`;
the JSON output records which one was used.

Follow the [environment setup](../README.md#1-clone-and-set-up-the-environment) for the CPU version pair or a matching GPU build. Then install `requirements.txt` and run the import check before evaluation.

## Configuration files

`--config` accepts YAML or JSON. Explicit flags on the command line always win.

* Classification training and caption training receive the file itself (`--config path`).
* Colorization, caption evaluation and classification evaluation scripts only take flags,
  so the CLI turns each key into a flag: `learning_rate: 0.001` becomes `--learning-rate 0.001`,
  `select_by_mae: true` becomes `--select-by-mae`, a list such as `methods: [greedy, beam3]`
  becomes `--methods greedy beam3`, and `false`/empty values are dropped.

Ready-made files: `configs/colorization.yaml`, `configs/colorization_eval.yaml`,
`configs/captioning.yaml`, `configs/captioning_eval.yaml`, plus the existing classification configs.

## How the two Milestone 2 tasks plug in

Both new tasks reuse the same Phase 1 encoder, the fine-tuned ResNet-50 in
`outputs/transfer_resnet50_finetune/` (`model_config.json` + `best_model.pth`), loaded
with `src.models.transfer_cnn.load_transfer_model`, which never downloads weights.

| | Colorization (members 1–2) | Captioning (members 3–4) |
|---|---|---|
| Encoder use | `encoder.features`, frozen; skip connections feed the decoder | frozen, 2,048-d pooled features |
| Decoder | U-Net-style decoder, `src.models.colorization` | LSTM, `src.models.caption_decoder` |
| Data | `src.models.colorization_dataset` (grayscale/colour pairs) | `src.data.caption_dataset`, `src.data.vocabulary` |
| Train | `src.train_colorization` | `src.training.train_captioning` |
| Evaluate | `src.evaluate_colorization` → PSNR, MAE | `src.evaluation.evaluate_captioning` → BLEU-1..4, ROUGE-L |
| Predict | `src.inference.colorization.colorize` | `src.inference.captioning.generate_caption` |
| Saved run | `best_colorization_model.pth` (stores encoder config) | `best_caption_model.pth` + `vocab.json` |

### Module contract

Each task's scripts follow the same contract, so the CLI routes them without
task-specific code beyond prediction:

1. Training and evaluation modules run as `__main__`, use `argparse`, and accept either
   `--config <yaml>` or one flag per config key, plus overrides such as `--epochs`,
   `--batch-size` and `--output-dir`.
2. Evaluation writes its metrics into the run's output folder. The benchmark reads
   `outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv` (or `outputs/colorization/evaluation_metrics.csv`)
   and `outputs/captioning/evaluation_metrics.json`:

   ```json
   {"model": "ResNet50-LSTM", "split": "validation", "best_method": "beam3",
    "bleu4": 0.655, "rouge_l": 0.744,
    "experiments": [{"method": "greedy", "bleu4": 0.497, "rouge_l": 0.633}, ...]}
   ```

   Scores may be on a 0–1 or 0–100 scale; `benchmark` normalises to 0–100 and reports one
   row per entry in `experiments`.
3. Inference functions raise `ValueError` with a clear message for a missing image,
   checkpoint, vocabulary or encoder; the CLI turns it into a clean error instead of a traceback.

Use the shared split in `data/splits/cub_classification_split.csv` (and, for captioning,
the captions in `data/processed/captions_official_train.jsonl`), so every task is
evaluated on the same 1,200 validation images.

## Results summary

The table below reports validation scores on 1,200 images. On the separate 5,794-image official test set, the selected classifier reached 75.99% Top-1, the L1 colorizer achieved 0.034722 MAE and 23.9454 dB PSNR, and beam 3 scored 66.67 BLEU-4 and 75.41 ROUGE-L. See [official evaluation commands](../README.md#official-cub-test-results). Full tables with published numbers are in
`outputs/benchmark/benchmark.md` (`python -m src.main benchmark`).

| Task | Model | Result |
|---|---|---|
| Classification | ResNet-50, full fine-tuning | Top-1 74.33%, Top-5 92.50%, macro F1 73.98% |
| Colorization | ResNet-50 encoder + U-Net decoder, L1 loss | PSNR 23.97 dB, MAE 0.0346 (grayscale copy: 21.63 dB) |
| Captioning | frozen ResNet-50 + LSTM, beam search k = 3 | BLEU-4 65.52, ROUGE-L 74.39 (greedy: 49.68 / 63.27) |

Caption scores use every reference caption of an image and our own tokenisation, while published
scores come from the official test set, so they are not a like-for-like comparison.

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
never download weights or the dataset. They cover:

* config parsing for every shipped file and the YAML/JSON-to-flag conversion (including lists);
* routing of `train`, `evaluate` and `predict` for all three tasks, with command-line flags
  overriding the config file;
* end-to-end colorization prediction, and end-to-end caption prediction with greedy and beam
  decoding, through the real model, vocabulary and inference modules;
* clean errors for missing images, checkpoints or required options;
* the benchmark, from synthetic outputs and from the files committed in `outputs/`.

Run the whole suite with `python -m pytest tests`.
