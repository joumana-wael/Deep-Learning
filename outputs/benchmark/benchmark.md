# Benchmark: our results vs published results

We selected models on 1,200 validation images and evaluated them on 5,794 official CUB test images. Classification training protocols vary. Published colorization scores use ImageNet and per-image PSNR, while ours pool RGB errors including padding. Caption scores use corpus BLEU-4 and the mean of the best ROUGE-L F1 across ten references per image, scaled to 100. Published protocols differ.

## Classification

| Method | Metric | Value | Evaluated on | Source |
|---|---|---:|---|---|
| Ours: frozen | Top-1 accuracy (%) | 57.54 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: frozen | Top-5 accuracy (%) | 85.74 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: frozen | Macro F1 (%) | 57.52 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: partial | Top-1 accuracy (%) | 74.37 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: partial | Top-5 accuracy (%) | 92.44 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: partial | Macro F1 (%) | 74.30 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: finetune | Top-1 accuracy (%) | 75.99 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: finetune | Top-5 accuracy (%) | 93.10 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: finetune | Macro F1 (%) | 75.98 | CUB official test (5,794) | outputs/test_evaluation/test_results.csv |
| Ours: scratch (ScratchCNN) | Top-1 accuracy (%) | 9.42 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: scratch (ScratchCNN) | Top-5 accuracy (%) | 26.25 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: scratch (ScratchCNN) | Macro F1 (%) | 7.76 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: frozen (resnet50 (frozen)) | Top-1 accuracy (%) | 58.25 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: frozen (resnet50 (frozen)) | Top-5 accuracy (%) | 85.75 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: frozen (resnet50 (frozen)) | Macro F1 (%) | 57.12 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: partial (resnet50 (partial)) | Top-1 accuracy (%) | 72.25 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: partial (resnet50 (partial)) | Top-5 accuracy (%) | 92.00 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: partial (resnet50 (partial)) | Macro F1 (%) | 71.37 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: finetune (resnet50 (finetune)) | Top-1 accuracy (%) | 74.33 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: finetune (resnet50 (finetune)) | Top-5 accuracy (%) | 92.50 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| Ours: finetune (resnet50 (finetune)) | Macro F1 (%) | 73.98 | shared validation split (1,200) | outputs/comparison/comparison_table.csv |
| ResNet-50 fine-tuned | Top-1 accuracy (%) | 84.50 | CUB-200-2011 official test | DAF-NET baseline table, arXiv:2001.02219 |
| ResNet-50 fine-tuned | Top-1 accuracy (%) | 81.70 | CUB-200-2011 official test | ICASC Table 7, arXiv:1811.07484 |
| ResNet-50 + SCI + CCI (CIN) | Top-1 accuracy (%) | 87.50 | CUB-200-2011 official test | Channel Interaction Networks, arXiv:2003.05235 |

## Colorization

| Method | Metric | Value | Evaluated on | Source |
|---|---|---:|---|---|
| Ours: Grayscale copy | MAE [0,1] | 0.042854 | CUB official test (5,794) | outputs/colorization/test/grayscale_baseline/evaluation_metrics.csv |
| Ours: Grayscale copy | PSNR (dB) | 21.7642 | CUB official test (5,794) | outputs/colorization/test/grayscale_baseline/evaluation_metrics.csv |
| Ours: L1 | MAE [0,1] | 0.034722 | CUB official test (5,794) | outputs/colorization_l1_vs_mse/l1/test/evaluation_metrics.csv |
| Ours: L1 | PSNR (dB) | 23.9454 | CUB official test (5,794) | outputs/colorization_l1_vs_mse/l1/test/evaluation_metrics.csv |
| Ours: MSE | MAE [0,1] | 0.036215 | CUB official test (5,794) | outputs/colorization_l1_vs_mse/mse/test/evaluation_metrics.csv |
| Ours: MSE | PSNR (dB) | 23.9516 | CUB official test (5,794) | outputs/colorization_l1_vs_mse/mse/test/evaluation_metrics.csv |
| Ours: Grayscale copy | PSNR (dB) | 21.6316 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: Grayscale copy | MAE [0,1] | 0.043450 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: L1 | PSNR (dB) | 23.9740 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: L1 | MAE [0,1] | 0.034587 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: MSE | PSNR (dB) | 23.9649 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: MSE | MAE [0,1] | 0.036010 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Zhang et al. 2016 | PSNR (dB) | 22.0400 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| Iizuka et al. 2016 | PSNR (dB) | 23.6900 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| Larsson et al. 2016 | PSNR (dB) | 24.9300 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| ChromaGAN | PSNR (dB) | 24.9800 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |

## Caption

| Method | Metric | Value | Evaluated on | Source |
|---|---|---:|---|---|
| Ours: ResNet50-LSTM, beam search, k=3 | BLEU-4 | 66.67 | CUB official test (5,794) | outputs/captioning/test/evaluation_metrics.json |
| Ours: ResNet50-LSTM, beam search, k=3 | ROUGE-L | 75.41 | CUB official test (5,794) | outputs/captioning/test/evaluation_metrics.json |
| Ours: ResNet50-LSTM, greedy | BLEU-4 | 49.68 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Ours: ResNet50-LSTM, greedy | ROUGE-L | 63.27 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Ours: ResNet50-LSTM, beam search, k=3 | BLEU-4 | 65.52 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Ours: ResNet50-LSTM, beam search, k=3 | ROUGE-L | 74.39 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Ours: ResNet50-LSTM, beam search, k=5 | BLEU-4 | 65.45 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Ours: ResNet50-LSTM, beam search, k=5 | ROUGE-L | 74.43 | shared validation split (1,200) | outputs/captioning/evaluation_metrics.json |
| Captioner trained on CUB only | BLEU-4 | 42.10 | CUB-200 test | Show, Adapt and Tell supplement (Chen et al. 2017) |
| Captioner trained on CUB only | ROUGE-L | 59.60 | CUB-200 test | Show, Adapt and Tell supplement (Chen et al. 2017) |
| MSCOCO pre-trained, fine-tuned on CUB | BLEU-4 | 59.00 | CUB-200 test | Show, Adapt and Tell supplement (Chen et al. 2017) |
| MSCOCO pre-trained, fine-tuned on CUB | ROUGE-L | 69.70 | CUB-200 test | Show, Adapt and Tell supplement (Chen et al. 2017) |

