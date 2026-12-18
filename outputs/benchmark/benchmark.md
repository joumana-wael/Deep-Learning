# Benchmark: our results vs published results

Our classification and colorization numbers use the shared 1,200-image validation split of the official CUB training set. Published numbers use the official CUB test set (classification, captioning) or ImageNet (colorization), often with larger inputs and longer training, so read this as a sanity check rather than a ranking. Our caption scores compare each generated caption with all reference captions of its image (corpus BLEU-4 with NLTK, mean ROUGE-L F1); published tokenisation and reference counts may differ.

## Classification

| Method | Metric | Value | Evaluated on | Source |
|---|---|---:|---|---|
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
| Ours: Grayscale copy | PSNR (dB) | 21.63 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: Grayscale copy | MAE [0,1] | 0.0434 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: L1 | PSNR (dB) | 23.97 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: L1 | MAE [0,1] | 0.0346 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: MSE | PSNR (dB) | 23.96 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Ours: MSE | MAE [0,1] | 0.0360 | shared validation split (1,200) | outputs/colorization_l1_vs_mse/l1_vs_mse_metrics.csv |
| Zhang et al. 2016 | PSNR (dB) | 22.04 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| Iizuka et al. 2016 | PSNR (dB) | 23.69 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| Larsson et al. 2016 | PSNR (dB) | 24.93 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |
| ChromaGAN | PSNR (dB) | 24.98 | ImageNet val, 1,000 images | ChromaGAN Table 2, arXiv:1907.09837 |

## Caption

| Method | Metric | Value | Evaluated on | Source |
|---|---|---:|---|---|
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

