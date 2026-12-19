# Bird Species Classification, Colorization and Captioning — Milestones 1 and 2

CSE 488 Deep Learning project using the caption-enriched CUB-200-2011 dataset. Milestone 1 covers exploratory data analysis, preprocessing, a CNN trained from scratch, ResNet-50 transfer learning, tuning, evaluation and Grad-CAM. Classification uses images and species labels; captions are prepared separately for later tasks.

Milestone 2 reuses the Phase 1 ResNet-50 encoder for two new tasks — image colorization (U-Net-style decoder) and image captioning — and brings all three tasks under one CLI, `python -m src.main`, with a benchmark against published results. Sections 1–9 below cover Milestone 1; sections 10–14 cover Milestone 2. Full integration details are in [`docs/integration.md`](docs/integration.md).

## 1. Clone and set up the environment

Run in an Anaconda/Miniconda terminal. If the repository is already cloned, open its root folder instead of cloning again.

```bash
git clone https://github.com/joumana-wael/Deep-Learning.git
cd Deep-Learning
conda create -n dl-project python=3.12 -y
conda activate dl-project
python -m pip install --upgrade pip
```

For a local CPU environment:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

The requirements include `nltk` and `rouge-score` for caption evaluation.

For an NVIDIA GPU, use the matching installation command from the [official PyTorch installer](https://pytorch.org/get-started/locally/) instead of the CPU command. In Colab or Kaggle, enable a GPU runtime and check the existing PyTorch installation before replacing it. Internet access is needed for the first dataset and pretrained-weight downloads.

 Check the selected environment:
```bash
python -c "import sys, torch, torchvision, datasets, nltk, rouge_score; print(sys.executable); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

These are dependency installation instructions, not a pinned reproduction of the original GPU environments. After validating your environment, record its packages with `python -m pip freeze > environment-freeze.txt`. Exact results may vary across hardware and library versions.

**Run all commands below from the repository root.** CPU is suitable for checking the data pipeline and inference; full training is much faster on a GPU.

## 2. Repository layout

```text
configs/                 Training, transfer, colorization and captioning (train + eval) configurations
data/splits/             Shared classification split CSV
data/processed/          Processed captions and review records
docs/                    Transfer-learning notes and integration guide
notebooks/               EDA, experiment and colorization notebooks
src/main.py              Unified Milestone 2 CLI (all tasks + benchmark)
src/benchmark.py         Our results vs published results
src/data/                Splits, captions, transforms, datasets and loaders
src/models/              Scratch CNNs, transfer model, colorization model and caption decoder
src/training/            Training, checkpoints, logging and comparisons
src/tuning/              Configuration generation and trial execution
src/evaluation/          Metrics, predictions, confusion matrix and Grad-CAM
src/inference/           Classification, colorization and captioning inference
src/train_colorization.py, src/evaluate_colorization.py   Colorization training/evaluation
outputs/                 Histories, metrics, figures, benchmark and available checkpoints
tests/test_integration.py  Offline integration tests for the CLI, all three tasks and the benchmark
```

## 3. Dataset and shared split

The loader downloads/caches [Multimodal-Fatima/CUB_train](https://huggingface.co/datasets/Multimodal-Fatima/CUB_train). It contains 5,994 images, 200 species and 10 caption entries per image. The [official test partition](https://huggingface.co/datasets/Multimodal-Fatima/CUB_test) contains 5,794 images and was used for final evaluation after model selection.

Use the committed `data/splits/cub_classification_split.csv`:

| Partition | Images |
|---|---:|
| Training | 4,794 |
| Validation | 1,200 |
| Official test, held separately | 5,794 |

The split uses seed 42, species stratification and image-hash groups. The two exact duplicate-image records stay together to prevent leakage. Do not regenerate a different split for each model. If the split CSV is missing, obtain the committed file from the team before training.

Preprocessing converts every image to RGB, resizes proportionally and pads to 224 × 224. Training uses random horizontal flipping with probability 0.5; validation is deterministic. Augmentation happens when loading an image, so it does not increase the stored training count. Scratch tensors use fixed mean/std `(0.5, 0.5, 0.5)` to map intensities approximately to [-1, 1]; these are not measured dataset statistics. Transfer training uses ImageNet normalization.

Captions are stored separately in `data/processed/captions_official_train.jsonl`. The current policy retains repeated and short captions, normalizes whitespace, and applies reviewed encoding repairs. Of 27 flagged encoding cases, 26 were repaired and one remains unresolved. Captions are not returned by the classification loader.

## 4. Verify and use the shared loaders

```bash
python -m src.data.loaders
```

Expected: 4,794 training images, 1,200 validation images, 200 classes, image tensors of shape `(32, 3, 224, 224)` and `torch.int64` labels of shape `(32,)`.

Teammates can import the loader directly:

```python
from src.data.loaders import create_classification_loaders


def main():
    train_loader, val_loader, class_names = create_classification_loaders(
        batch_size=32,
        seed=42,
        num_workers=0,
        augment_training=True,
    )
    images, labels = next(iter(train_loader))
    print(images.shape, labels.shape, len(class_names))
    # Use these loaders in your training and validation loops.


if __name__ == "__main__":
    main()
```

Seed model initialization separately; loader seeds do not initialize model weights. Use the transfer-training entry points below for their matching model preprocessing.

## 5. Train models

Use new output directories for new experiments. Fixed-setting scripts below reuse their listed destinations, so preserve previous results before rerunning them.

### Original scratch baseline

```bash
python -m src.training.train_scratch
```

Trains the 440,776-parameter `ScratchCNN` for 20 epochs with Adam, initial learning rate 0.001 and batch size 8. Outputs include `outputs/scratch_cnn_v2/training_history.csv` and `best_model.pth`. Despite the folder name, this is the original four-block CNN.

### Deeper scratch model

```bash
python -m src.training.train_scratch_v2
```

Trains `ScratchCNNV2`, with 2,430,984 parameters, for 30 epochs. It uses Adam, learning rate 0.001, batch size 8, weight decay 0.0001 and dropout 0.5. Outputs go to `outputs/scratch_cnn_v3/`.

### Configurable scratch training and resumption

```bash
python -m src.training.train --config configs/training.yaml --epochs 20 --batch-size 8 --learning-rate 0.001 --seed 42 --output-dir outputs/my_scratch_run
```

Resume an interrupted run from its latest checkpoint:

```bash
python -m src.training.train --config configs/training.yaml --epochs 20 --batch-size 8 --learning-rate 0.001 --seed 42 --resume-from outputs/my_scratch_run/last_checkpoint.pth --output-dir outputs/my_scratch_run
```

`--epochs 20` means a total target of 20 epochs, not 20 additional epochs. Keep the model and data settings consistent. This engine restores model, optimizer and scheduler state, but does not restore every random-generator state; exact uninterrupted-run equivalence is not guaranteed. Its checkpoint format should not be assumed interchangeable with every evaluation script.

### ResNet-50 transfer learning

```bash
python -m src.training.train_transfer --config configs/transfer_frozen.json --output-dir outputs/my_resnet50_frozen
python -m src.training.train_transfer --config configs/transfer_partial.json --output-dir outputs/my_resnet50_partial
python -m src.training.train_transfer --config configs/transfer_finetune.json --output-dir outputs/my_resnet50_finetune
```

Frozen training updates the classifier; partial fine-tuning updates layer4 and the classifier; full fine-tuning updates the entire network. The configurations use 15 epochs, batch size 32, AdamW and seed 42. Save the checkpoint, `model_config.json`, history and run summary together.

## 6. Hyperparameter search and experiment tracking

```bash
python -m src.tuning.run_experiments
```

This launches training: four grid trials followed by three random-search trials, five epochs each. The space is learning rate `{0.001, 0.0005}` × batch size `{8, 16}`; random search samples without replacement with seed 42. New outputs go to `outputs/grid_search/` and `outputs/random_search/`.

Historical four-trial grid results are in `outputs/phase2_tuning/`. A random-search implementation exists, but completed random-search results were not present in the reviewed artifacts. Running the command above creates new evidence; it does not recover earlier results.

The shared engine/trial runner logs to `sqlite:///mlflow.db`. From the same repository root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Preserve the database and artifact directories when leaving temporary GPU sessions. Not every standalone training script is guaranteed to use MLflow; retain CSV histories and configuration files as well.

## 7. Evaluate the original scratch checkpoint

First ensure `outputs/scratch_cnn_v2/best_model.pth` is an actual downloaded checkpoint, not a missing file or Git LFS pointer. Train the original baseline or obtain its checkpoint from the team if necessary.

```bash
python -m src.evaluation.evaluate --checkpoint outputs/scratch_cnn_v2/best_model.pth --output-dir outputs/evaluation/scratch_cnn --batch-size 32
```

The evaluation uses the shared validation partition and writes `metrics.json`. Generate the prediction CSVs and confusion matrix separately:

```bash
python -m src.evaluation.error_analysis --checkpoint outputs/scratch_cnn_v2/best_model.pth --output-dir outputs/evaluation/scratch_cnn
python -m src.evaluation.confusion_matrix --checkpoint outputs/scratch_cnn_v2/best_model.pth --output-dir outputs/evaluation/scratch_cnn
```

Inspect `all_predictions.csv`, `misclassified_samples.csv` and the confusion-matrix outputs. Top-1 measures the highest-scoring prediction; Top-5 checks whether the true class appears among the five highest scores; macro F1 weights species equally.

This evaluator reconstructs the original ScratchCNN. Do not pass a deeper CNN or ResNet checkpoint to it.

### Compare saved training histories

```bash
python -m src.training.compare_models --run scratch=outputs/scratch_cnn_v2 --run frozen=outputs/transfer_resnet50_frozen --run partial=outputs/transfer_resnet50_partial --run full=outputs/transfer_resnet50_finetune --skip-eval --output-dir outputs/comparison_histories
```

`--skip-eval` produces history-based comparisons without loading checkpoints. It cannot generate missing Top-5 or macro-F1 scores. Omit it only when the matching checkpoints and model configurations are available for the supported architectures.

## 8. Predict a bird species

```bash
python -m src.evaluation.predict "path/to/bird.jpg" --checkpoint outputs/scratch_cnn_v2/best_model.pth
```

Replace the image path with a real file. This CPU inference command loads the original ScratchCNN, applies deterministic validation transforms and prints a predicted species and softmax score. It expects the original training checkpoint with `model_state_dict` and `class_names`. Scores are not calibrated confidence estimates. A shared inference command for the deeper CNN and ResNet-50 is not implemented by this module.

## 9. Grad-CAM

```bash
python -m src.evaluation.gradcam
```

Requires the `grad-cam` package installed above. The current script uses CPU, the original checkpoint, and `model.features[14]` (the last block's ReLU activation) as its target layer. Maps explain the predicted class logit. Files are written to `outputs/evaluation/scratch_cnn/gradcam/`.

The script processes the first five validation images, all Black footed Albatross examples; the saved five cases are incorrect predictions. This is a limited qualitative subset, not a balanced survey. Additional correct cases in the report were generated separately during report verification and are not produced by this script unchanged. Highlighted background or bird regions are diagnostic observations, not proof of causal reasoning.


## 10. Milestone 2: unified CLI

All three tasks run through one entry point. It does not reimplement anything: each command runs that task's own script, and any extra option is passed through unchanged. The Milestone 1 commands above keep working.

```bash
python -m src.main {train,evaluate,predict} --task {classification,colorization,caption} [options]
python -m src.main benchmark
python -m src.main <command> --help
```

`--config` accepts YAML or JSON; flags given on the command line override the file. Every config sets `seed: 42`.

| Command | classification | colorization | caption |
|---|---|---|---|
| `train` | `src.training.train` / `src.training.train_transfer` | `src.train_colorization` | `src.training.train_captioning` |
| `evaluate` | `src.evaluation.evaluate` / `src.training.compare_models` | `src.evaluate_colorization` | `src.evaluation.evaluate_captioning` |
| `predict` | `src.inference.classification` | `src.inference.colorization` | `src.inference.captioning` |

Classification through the new CLI:

```bash
python -m src.main train    --task classification --model transfer --config configs/transfer_finetune.json --output-dir outputs/my_finetune
python -m src.main evaluate --task classification --checkpoint outputs/scratch_cnn_v2/best_model.pth --output-dir outputs/evaluation/scratch_cnn
python -m src.main predict  --task classification --image path/to/bird.jpg --checkpoint outputs/transfer_resnet50_finetune
```

## 11. Colorization

The model uses the fine-tuned Phase 1 ResNet-50 as its encoder and a U-Net-style decoder. Training needs the fine-tuned classification run (`model_config.json` + `best_model.pth`, default `outputs/transfer_resnet50_finetune`) and the shared split, so colorization is trained and evaluated on the same 4,794 / 1,200 images as classification.

```bash
# Skip training if you downloaded the selected checkpoint
python -m src.main train    --task colorization --config configs/colorization.yaml
python -m src.main evaluate --task colorization --config configs/colorization_eval.yaml
python -m src.main predict  --task colorization --image path/to/bird.jpg --checkpoint outputs/colorization_l1_20ep --output colorized.png
```

Place the selected L1 weights at `outputs/colorization_l1_20ep/best_colorization_model.pth` (epoch 17, validation MAE 0.034587). Training and evaluation also require `best_model.pth` and `model_config.json` in `outputs/transfer_resnet50_finetune/`. Use the YAML commands above for matched L1. Direct scripts retain the original baseline defaults in `outputs/colorization/`.

For a fresh MSE comparison, use a new directory throughout.

```bash
python -m src.main train --task colorization --config configs/colorization.yaml --loss mse --output-dir outputs/mse_repeat
python -m src.main evaluate --task colorization --config configs/colorization_eval.yaml --checkpoint outputs/mse_repeat/best_colorization_model.pth --output-dir outputs/mse_repeat
python -m src.main predict --task colorization --checkpoint outputs/mse_repeat --image path/to/bird.jpg --output mse_repeat.png
```

`configs/colorization.yaml` trains for 20 epochs with batch size 8, learning rate 0.001 and L1 loss, keeping the checkpoint with the best validation MAE. Prediction needs only the colorization checkpoint and writes a 224 × 224 RGB image.

Results on the 1,200-image validation split (`outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv`):

| Model | PSNR (dB) ↑ | MAE ↓ |
|---|---:|---:|
| Grayscale copy (baseline) | 21.63 | 0.0434 |
| L1 loss | 23.97 | 0.0346 |
| MSE loss | 23.96 | 0.0360 |

Training histories and per-run metrics are in `outputs/colorization/` and `outputs/colorization_l1_vs_mse/`, with sample image grids and the Kaggle notebooks in `notebooks/`.

### Inspect the archived colorization runs in MLflow

From the repository root, run these commands in the project environment.

```bash
python -m src.training.import_colorization_runs
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select **CUB colorization**. Filter by `tags.purpose = 'final'` to compare the three 20-epoch runs. Use `checkpoint_mae` and `checkpoint_psnr_db` for the selected models. The last recorded epoch can differ from the selected epoch.

These are retrospective imports. Timestamps and durations describe the import. The original L1 history records loss only, with MAE and PSNR available for its selected checkpoint. The three smoke tests use rounded Kaggle notebook output. Checkpoint references record the original run paths. Weights are distributed separately.

The importer verifies MLflow metrics against their sources and reuses identical completed imports. It refreshes `mlflow_runs.csv`, `mlflow_epochs.csv` and `mlflow_comparison.png` under `outputs/colorization_l1_vs_mse/`. Run IDs vary between databases. Keep `mlflow.db` and `mlruns/` local.

## 12. Captioning

Captioning connects the frozen Phase 1 ResNet-50 encoder (2,048-d pooled features) to an LSTM decoder (embedding 256, hidden 512, vocabulary of 1,134 words) trained on `data/processed/captions_official_train.jsonl`. It uses the same shared split, so captions are scored on the same 1,200 validation images as the other tasks.

```bash
# Fresh training only. Use a new output directory for each run.
python -m src.data.build_vocabulary
python -m src.main train --task caption --config configs/captioning.yaml --output-dir outputs/captioning_new
python -m src.main evaluate --task caption --config configs/captioning_eval.yaml --checkpoint outputs/captioning_new/best_caption_model.pth --output-dir outputs/captioning_new

# Shared checkpoint. Skip the training steps above when using this model.
python -m src.main evaluate --task caption --config configs/captioning_eval.yaml --output-dir outputs/caption_check
python -m src.main predict  --task caption --image path/to/bird.jpg --checkpoint outputs/captioning
python -m src.main predict  --task caption --image path/to/bird.jpg --checkpoint outputs/captioning --decoding greedy
```

Fresh training reads `data/processed/vocabulary.json` from the vocabulary builder and saves a matching `vocab.json` in the new run folder. Keep the original vocabulary with each checkpoint.

For the shared model, put `best_caption_model.pth` and its matching `vocab.json` in `outputs/captioning/`. The encoder needs `best_model.pth` and `model_config.json` in `outputs/transfer_resnet50_finetune/`. Prediction accepts a directory or checkpoint file. Evaluation requires the file path. Both use RGB conversion, proportional resizing, gray padding to 224 × 224 and ImageNet normalization. Prediction defaults to `beam3` and also accepts `greedy` or `beam5`.

Evaluation writes `evaluation_metrics.json`, `generation_comparison.csv` and `generated_captions.csv`. For a quick check, append `--limit 5` and use a separate output directory. To recreate the archived figures, copy the full 1,200-image `generated_captions.csv` from the shared model evaluation into `outputs/captioning/` alongside the matching metrics and history, then run `python -m src.evaluation.visualize_captioning`.

For final evaluation on all 5,794 official CUB test images, run the following from the repository root. Beam size 3 was selected by validation BLEU-4. Test metrics and predictions go to `outputs/captioning/test/`. Adding `--limit 32` writes a preview to `outputs/captioning/test_preview/`.

```bash
python -m src.evaluation.evaluate_captioning --split test --checkpoint outputs/captioning/best_caption_model.pth
```

Results on the 1,200-image validation split (`outputs/captioning/evaluation_metrics.json`, checkpoint epoch 9). Every generated caption is compared with all reference captions of its image:

| Decoding | BLEU-4 ↑ | ROUGE-L ↑ | Avg. length (words) | Decoding time per image |
|---|---:|---:|---:|---:|
| Greedy | 49.68 | 63.27 | 13.2 | 0.4 ms |
| Beam search, k = 3 | **65.52** | 74.39 | 12.0 | 13.0 ms |
| Beam search, k = 5 | 65.45 | **74.43** | 12.0 | 20.9 ms |

Beam search adds about 16 BLEU-4 points over greedy decoding. Going from k = 3 to k = 5 changes nothing measurable while taking 60% longer, so k = 3 is the default.

## 13. Demonstration, official tests and benchmarking

Download [Final Models](https://drive.google.com/drive/folders/1ANQlQYXVybqPZ5nx6vEDQaQza43cy9_K). Copy the fine-tuned classifier and matched L1 run folders under `outputs/`. Put the caption weights and matching vocabulary in `outputs/captioning/` as described above.

### End-to-end demo

Run from the repository root. Both examples are validation images. The classifier and captioner receive RGB. The colorizer receives grayscale. The command saves a comparison in `outputs/demo/<image stem>/`. Omit `--show` on a headless machine.

```bash
python -m src.demo --image demo/Palm_Warbler_0060_168686.png --show
python -m src.demo --image demo/Black_Footed_Albatross_0009_34.png --show
```

### Official CUB test results

We selected checkpoints and beam width on 1,200 validation images, then evaluated on 5,794 official test images.

| Selected model | Official test scores |
|---|---|
| Fully fine-tuned ResNet-50 | Top-1 75.99%, Top-5 93.10%, macro F1 75.98% |
| L1 colorizer, epoch 17 | MAE 0.034722, PSNR 23.9454 dB |
| LSTM, epoch 9, beam 3 | BLEU-4 66.67, ROUGE-L 75.41 (0–100) |

To reproduce the three classifier rows, also place the frozen and partial weights and configs in the corresponding folders. The second colorization command requires the MSE checkpoint. The following commands regenerate saved test files. Use separate output directories for exploratory runs.

```bash
python -m src.evaluation.evaluate_test --split test --run frozen=outputs/transfer_resnet50_frozen --run partial=outputs/transfer_resnet50_partial --run finetune=outputs/transfer_resnet50_finetune
python -m src.evaluate_colorization --split test --checkpoint outputs/colorization_l1_20ep/best_colorization_model.pth --output-dir outputs/colorization_l1_vs_mse/l1
python -m src.evaluate_colorization --split test --checkpoint outputs/colorization_mse_20ep/best_colorization_model.pth --output-dir outputs/colorization_l1_vs_mse/mse
python -m src.evaluate_colorization --split test --grayscale-baseline
python -m src.evaluation.evaluate_captioning --split test --checkpoint outputs/captioning/best_caption_model.pth
```

### Benchmark from saved results

```bash
python -m src.main benchmark
```

This offline command writes [Markdown](outputs/benchmark/benchmark.md) and [CSV](outputs/benchmark/benchmark.csv) with separate test, validation and published rows. It reads the classifier test table, the three individual colorization test CSVs and the caption test JSON. A new individual colorization evaluation does not overwrite the comparison table. Only beam 3 was evaluated on test. Greedy and beam 5 scores are validation only.

Published CUB classification results use different training protocols. ImageNet colorization scores average per-image PSNR, while we pool RGB errors across CUB images including padding. Published caption reference selection and tokenization may differ. These differences limit direct comparisons.

## 14. Reproducibility and tests

* Every config sets `seed: 42`, and all tasks use the committed split in `data/splits/cub_classification_split.csv`.
* `requirements.txt` lists the imported packages with minimum versions, including `nltk` and `rouge-score` for caption evaluation. Record your exact environment with `python -m pip freeze > environment-freeze.txt`.
* Checkpoints (`*.pth`) are git-ignored; keep each checkpoint with its `model_config.json`, config file and history CSV.

Run the offline integration tests (no dataset or weight downloads, a few seconds). They cover CLI routing and config handling for all three tasks, end-to-end colorization and caption prediction with tiny random models, and the benchmark:

```bash
python -B -m unittest discover -s tests -p "test_integration.py" -v
```

Run the whole suite with `python -m pytest tests`.
