import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transfer_cnn import load_transfer_model


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat([x, skip], dim=1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        return x


class ColorizationModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

        # Freeze the pretrained encoder initially
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Decoder blocks (assuming ResNet-50 feature channel sizes)
        self.decoder1 = DecoderBlock(2048, 1024, 512)
        self.decoder2 = DecoderBlock(512, 512, 256)
        self.decoder3 = DecoderBlock(256, 256, 128)
        self.decoder4 = DecoderBlock(128, 64, 64)

        # Final refinement and RGB prediction in [-1, 1]
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, grayscale):
        if grayscale.ndim == 3:
            grayscale = grayscale.unsqueeze(1)

       
        # Convert grayscale from [-1, 1] to [0, 1]
        x = (grayscale + 1.0) / 2.0

        # Repeat grayscale into three channels
        x = x.repeat(1, 3, 1, 1)

        # Apply ImageNet normalization
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        x = (x - mean) / std

        # Extract encoder features
        stem = self.encoder[:3](x)
        x = self.encoder[3](stem)

        layer1 = self.encoder[4](x)
        layer2 = self.encoder[5](layer1)
        layer3 = self.encoder[6](layer2)
        layer4 = self.encoder[7](layer3)

        # Decode using skip connections
        x = self.decoder1(layer4, layer3)
        x = self.decoder2(x, layer2)
        x = self.decoder3(x, layer1)
        x = self.decoder4(x, stem)

        # Upsample to original image size
        x = F.interpolate(
            x,
            size=grayscale.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        return self.final_conv(x)

    def train(self, mode=True):
        super().train(mode)

        # Keep the frozen encoder in evaluation mode
        self.encoder.eval()

        return self




def load_colorization_model(checkpoint_dir, device="cpu"):
    encoder_model, config = load_transfer_model(
        checkpoint_dir,
        device=device
    )

    model = ColorizationModel(encoder_model.features)

    return model.to(device), config
    