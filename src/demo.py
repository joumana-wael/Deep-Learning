"""Run from the Deep-Learning root with python -m src.demo."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.data.transforms import ResizeAndPad
from src.inference.classification import predict
from src.inference.colorization import colorize
from src.inference.captioning import generate_caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path("outputs/demo") / args.image.stem
    out.mkdir(parents=True, exist_ok=True)
    rgb = ResizeAndPad()(Image.open(args.image))
    gray = TF.to_pil_image(TF.rgb_to_grayscale(TF.to_tensor(rgb)))
    result = predict(args.image, "outputs/transfer_resnet50_finetune", device="cpu")
    best = result["predictions"][0]
    title = f"Predicted species   {best['class_name']}   ({best['probability']:.1%})"
    print(title, flush=True)
    path = out / "colorized.png"
    colorize(args.image, "outputs/colorization_l1_20ep", path, device="cpu")
    print("Colorized image saved to", path, flush=True)
    caption = generate_caption(args.image, "outputs/captioning/best_caption_model.pth",
                               device="cpu", method="beam", beam_size=3)["caption"]
    print("Beam 3 caption:", caption)
    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    fig.subplots_adjust(left=.03, right=.97, top=.83, bottom=.24, wspace=.06)
    for ax, img, label in zip(axes, [rgb, gray, Image.open(path)],
                              ["Original RGB", "Grayscale input", "L1 reconstruction"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title, fontsize=18, color="#163153", weight="bold")
    fig.text(.04, .18, "Beam 3     " + caption, fontsize=13, wrap=True)
    if args.image.stem in {"Black_Footed_Albatross_0009_34", "Palm_Warbler_0060_168686"}:
        with open("data/processed/captions_official_train.jsonl", encoding="utf-8") as f:
            ref = next(r for r in map(json.loads, f) if r["file_name"] == args.image.stem + ".jpg")
        print("Reference:", ref["captions"][0])
        fig.text(.04, .08, "Reference     " + ref["captions"][0], fontsize=12, wrap=True)
    fig.savefig(out / "demo.png", dpi=140)
    print("Comparison saved to", out / "demo.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
