from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFTConv2d(nn.Module):
    """
    Modern replacement for the repository's obsolete torch.rfft-based
    FFTConv2d implementation.

    This reproduces the original correlation-style convolution:
    - reflective padding
    - kernel size 701
    - output has exactly the original image size
    """

    def __init__(
        self,
        kernel_size: int = 701,
        padding: int = 350,
        padding_mode: str = "reflect",
    ):
        super().__init__()

        self.kernel_size = kernel_size
        self.padding = padding
        self.padding_mode = padding_mode

        self.weight = nn.Parameter(
            torch.zeros(1, 1, kernel_size, kernel_size)
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim != 4 or signal.shape[1] != 1:
            raise ValueError(
                "Expected tensor with shape [batch, 1, height, width], "
                f"received {tuple(signal.shape)}."
            )

        padded_signal = F.pad(
            signal,
            (self.padding, self.padding, self.padding, self.padding),
            mode=self.padding_mode,
        )

        padded_height = padded_signal.shape[-2]
        padded_width = padded_signal.shape[-1]

        kernel = self.weight
        kernel_height = kernel.shape[-2]
        kernel_width = kernel.shape[-1]

        kernel_padded = F.pad(
            kernel,
            (
                0,
                padded_width - kernel_width,
                0,
                padded_height - kernel_height,
            ),
        )

        # The old repository calculates:
        # IFFT(FFT(signal) * conjugate(FFT(kernel))).
        # This is correlation, matching torch Conv2d behavior.
        signal_fft = torch.fft.rfftn(
            padded_signal,
            dim=(-2, -1),
        )
        kernel_fft = torch.fft.rfftn(
            kernel_padded,
            dim=(-2, -1),
        )

        output = torch.fft.irfftn(
            signal_fft * torch.conj(kernel_fft),
            s=(padded_height, padded_width),
            dim=(-2, -1),
        )

        output_height = padded_height - kernel_height + 1
        output_width = padded_width - kernel_width + 1

        return output[..., :output_height, :output_width].contiguous()


class BlurOp(nn.Module):
    """
    Reproduction of reference/networks.py -> BlurOp.

    y_hat = radial_distortion(FFT_reflective_convolution(x, kernel))

    Notes:
    - inp_size=2360 is the HDC image width.
    - Images are 1460 x 2360.
    - The original repository builds a 2360 x 2360 square grid,
      reflect-pads the image vertically, performs grid_sample, then crops.
    - rd_params is initialized as [0.2, 0.2] and internally multiplied by
      rd_fac=1e-3, exactly like the released implementation.
    """

    def __init__(
        self,
        inp_size: int = 2360,
        kernel_size: int = 701,
        rd_params: tuple[float, float] = (0.2, 0.2),
        rd_fac: float = 1e-3,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")

        self.inp_size = inp_size
        self.kernel_size = kernel_size

        self.conv2d = FFTConv2d(
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode="reflect",
        )

        self.register_buffer(
            "rd_fac",
            torch.tensor(rd_fac, dtype=torch.float32),
        )

        self.rd_params = nn.Parameter(
            rd_fac * torch.tensor(rd_params, dtype=torch.float32)
        )

        domain_x = torch.linspace(-1.0, 1.0, inp_size)
        domain_y = torch.linspace(-1.0, 1.0, inp_size)

        # Explicit "ij" matches the repository's old torch.meshgrid behavior.
        grid_x, grid_y = torch.meshgrid(
            domain_x,
            domain_y,
            indexing="ij",
        )

        self.register_buffer("grid_x", grid_x.unsqueeze(0))
        self.register_buffer("grid_y", grid_y.unsqueeze(0))
        self.register_buffer(
            "rad",
            torch.sqrt(grid_x.square() + grid_y.square()).unsqueeze(0),
        )

    def _radial_grid(self, inverse: bool) -> torch.Tensor:
        radial_factor = (
            1.0
            + self.rd_params[0] / self.rd_fac * self.rad.square()
            + self.rd_params[1] / self.rd_fac * self.rad.pow(4)
        )

        if inverse:
            radial_x = self.grid_x / radial_factor
            radial_y = self.grid_y / radial_factor
        else:
            radial_x = self.grid_x * radial_factor
            radial_y = self.grid_y * radial_factor

        # The transpose matches reference/networks.py exactly.
        return torch.cat(
            [radial_x.unsqueeze(-1), radial_y.unsqueeze(-1)],
            dim=-1,
        ).transpose(1, 2)

    def distort(self, image: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = image.shape

        if channels != 1 or width != self.inp_size:
            raise ValueError(
                f"Expected [batch, 1, height, {self.inp_size}], "
                f"received {tuple(image.shape)}."
            )

        size_difference = width - height

        if size_difference < 0 or size_difference % 2 != 0:
            raise ValueError(
                "HDC input must have an even width-height difference. "
                f"Received height={height}, width={width}."
            )

        vertical_padding = size_difference // 2

        padded = F.pad(
            image,
            (0, 0, vertical_padding, vertical_padding),
            mode="reflect",
        )

        grid = self._radial_grid(inverse=False).expand(
            batch, -1, -1, -1
        )

        distorted = F.grid_sample(
            padded,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

        return distorted[
            ...,
            vertical_padding : width - vertical_padding,
            :,
        ]

    def undistort(self, image: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = image.shape

        if channels != 1 or width != self.inp_size:
            raise ValueError(
                f"Expected [batch, 1, height, {self.inp_size}], "
                f"received {tuple(image.shape)}."
            )

        size_difference = width - height

        if size_difference < 0 or size_difference % 2 != 0:
            raise ValueError(
                "HDC input must have an even width-height difference."
            )

        vertical_padding = size_difference // 2

        padded = F.pad(
            image,
            (0, 0, vertical_padding, vertical_padding),
            mode="reflect",
        )

        grid = self._radial_grid(inverse=True).expand(
            batch, -1, -1, -1
        )

        undistorted = F.grid_sample(
            padded,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

        return undistorted[
            ...,
            vertical_padding : width - vertical_padding,
            :,
        ]

    def enforce_nonnegative_kernel(self) -> None:
        """
        Must be called immediately after optimizer.step().

        This exactly follows the released repository, which applies
        clamp_min(0.0). It does not normalize kernel mass.
        """
        with torch.no_grad():
            self.conv2d.weight.clamp_(min=0.0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.distort(self.conv2d(image))


def smoke_test() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this test.")

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = BlurOp().to(device)

    # A centered delta kernel makes the convolution initially close to identity.
    with torch.no_grad():
        center = model.kernel_size // 2
        model.conv2d.weight[0, 0, center, center] = 1.0

    image = torch.rand(
        1,
        1,
        1460,
        2360,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    prediction = model(image)
    loss = prediction.square().mean()
    loss.backward()

    print("FORWARD-OPERATOR SMOKE TEST PASSED")
    print("Input shape: ", tuple(image.shape))
    print("Output shape:", tuple(prediction.shape))
    print("Loss:", float(loss.detach().cpu()))
    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated(device) / 1024**3,
            2,
        ),
        "GB",
    )
    print(
        "Radial parameters:",
        model.rd_params.detach().cpu().tolist(),
    )


if __name__ == "__main__":
    smoke_test()