from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


BASE_DIR = Path(__file__).resolve().parent
IMAGE_HEIGHT = 1460
IMAGE_WIDTH = 2360


def load_blur_op():
    path = BASE_DIR / "04_forward_operator.py"
    spec = importlib.util.spec_from_file_location("forward_operator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BlurOp


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Level5UNet(nn.Module):
    """
    Full-resolution modified U-Net.

    The initial 2x average pooling follows the released architecture's
    intro_pooling=2 behavior. Base features are 16 so it fits safely on
    a 6 GB RTX 3050 with mixed precision and batch size 1.
    """

    def __init__(self, base_features: int = 8):
        super().__init__()

        b = base_features

        self.intro_pool = nn.AvgPool2d(2, 2)

        self.enc1 = ConvBlock(1, b)
        self.enc2 = ConvBlock(b, b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4)
        self.enc4 = ConvBlock(b * 4, b * 8)
        self.bridge = ConvBlock(b * 8, b * 16)

        self.pool = nn.MaxPool2d(2, 2)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, 2)
        self.dec4 = ConvBlock(b * 16, b * 8)

        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2)
        self.dec3 = ConvBlock(b * 8, b * 4)

        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2)
        self.dec2 = ConvBlock(b * 4, b * 2)

        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, 2)
        self.dec1 = ConvBlock(b * 2, b)

        self.restore = nn.ConvTranspose2d(b, b, 2, 2)
        self.output = nn.Conv2d(b, 1, 1)

    @staticmethod
    def match_size(x, reference):
        if x.shape[-2:] != reference.shape[-2:]:
            x = F.interpolate(
                x,
                size=reference.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return x

    def forward(self, x):
        original_size = x.shape[-2:]

        x = self.intro_pool(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bridge = self.bridge(self.pool(e4))

        d4 = self.up4(bridge)
        d4 = self.match_size(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.match_size(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.match_size(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.match_size(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        output = self.restore(d1)
        output = self.match_size(output, x)
        output = self.output(output)

        # Restore the original 1460 x 2360 dimensions.
        output = F.interpolate(
            output,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )

        return output


class Level5DeblurPipeline(nn.Module):
    """
    Inference/training pipeline:

        blurred CAM02
        -> inverse radial distortion
        -> modified U-Net
        -> restored sharp image
    """

    def __init__(self, base_features: int = 8):
        super().__init__()

        BlurOp = load_blur_op()

        self.forward_model = BlurOp(
            inp_size=IMAGE_WIDTH,
            kernel_size=701,
            rd_params=(0.2, 0.2),
            rd_fac=1e-3,
        )

        self.deblurrer = Level5UNet(
            base_features=base_features,
        )

        # The forward model is used only for its learned inverse-distortion
        # parameters and coordinate grid. Its kernel is frozen.
        for parameter in self.forward_model.parameters():
            parameter.requires_grad_(False)

    def load_forward_checkpoint(self, checkpoint_path: Path, device):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        self.forward_model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.forward_model.eval()

    def forward(self, blurred):
        undistorted = self.forward_model.undistort(blurred)
        return self.deblurrer(undistorted)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = Level5DeblurPipeline(base_features=8).to(device)

    checkpoint_path = (
        BASE_DIR
        / "checkpoints"
        / "level_05"
        / "forward"
        / "epoch_005.pt"
    )

    model.load_forward_checkpoint(checkpoint_path, device)

    # AMP reduces memory use on the 6 GB GPU.
    image = torch.rand(
        1,
        1,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        device=device,
        dtype=torch.float32,
    )

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(image)
        loss = output.square().mean()

    loss.backward()

    print("U-NET SMOKE TEST PASSED")
    print("Input shape: ", tuple(image.shape))
    print("Output shape:", tuple(output.shape))
    print("Loss:", float(loss.detach().cpu()))
    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated(device) / 1024**3,
            2,
        ),
        "GB",
    )


if __name__ == "__main__":
    main()