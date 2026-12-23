"""
DDPM noise schedule, training loss, and a reverse-sampling loop with
optional Diffusion Posterior Sampling (DPS) guidance.

This is where the guide's intuition turns into code: diffusion sampling
starts from pure noise and, step by step, moves mass back toward a
plausible sharp image ("accumulating the scattered energy back"). Plain
conditional DDPM sampling only uses the blurry image as a conditioning
signal fed into the network. DPS guidance goes further and uses the
*known* forward model (forward_model.py, fit in Phase 1 from real
kernel+distortion data) to explicitly pull each step toward an image
that, when blurred through that exact operator, matches the real
observation. That makes the sampler consistent with the physics already
validated in the project instead of trusting the network to have learned
the degradation implicitly -- the same reasoning that motivated using
the forward model inside the plain U-Net (InverseRadialDistortion
preprocessing) in PROJ/LATEST.ipynb.
"""
import torch
import torch.nn.functional as F


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999)


class GaussianDiffusion:
    def __init__(self, timesteps=1000, device='cuda'):
        self.T = timesteps
        self.device = device
        betas = cosine_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    def q_sample(self, x0, t, noise):
        """x0 here is already in the internal [-1,1] diffusion convention."""
        a = self.sqrt_alphas_cumprod[t][:, None, None, None]
        b = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return a * x0 + b * noise

    def training_loss(self, model, x0, blurry, t):
        """x0, blurry: [0,1] physical images (dataset.py's convention).
        Internally rescaled to [-1,1] -- standard DDPM practice, so the
        cosine schedule's SNR curve (calibrated assuming ~unit-variance,
        zero-centered data) actually reaches near-pure noise by t=T. Project
        notes flagged staying in [0,1] as the first thing to revisit if loss
        plateaus oddly early -- it has, consistently, across every training
        recipe tried (60 epochs, 200 epochs, synthetic pretrain+finetune all
        landed in the same loss band and the same bad PSNR range), so this
        is that revisit.
        """
        x0_scaled = x0 * 2 - 1
        blurry_scaled = blurry * 2 - 1
        noise = torch.randn_like(x0_scaled)
        x_t = self.q_sample(x0_scaled, t, noise)
        pred_noise = model(x_t, blurry_scaled, t)
        return F.mse_loss(pred_noise, noise)

    def _predict_x0(self, x_t, t, pred_noise):
        # No @torch.no_grad() here: p_sample_loop's DPS branch needs
        # autograd.grad(residual, x_t) to flow back through this, through
        # forward_model.apply(), to compute the physics-consistency
        # correction. The no_grad version severed that graph entirely --
        # confirmed by an actual crash ("does not require grad and does
        # not have a grad_fn") the first time DPS guidance was ever run.
        # Returns x0 in the internal [-1,1] convention -- callers that need
        # the true [0,1] physical image (forward_model.apply, final output)
        # must rescale via (x+1)/2 themselves.
        a = self.sqrt_alphas_cumprod[t][:, None, None, None]
        b = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return (x_t - b * pred_noise) / a

    def p_sample_loop(self, model, blurry, shape, forward_model=None,
                       guidance_scale=1.0, ddim_steps=None):
        """
        model: ConditionalUNet
        blurry: [B,1,H,W] the real observed blurry image (conditioning + DPS target)
        forward_model: optional ForwardModel instance for DPS guidance.
                       If None, falls back to plain conditional sampling.
        guidance_scale: strength of the physics-consistency correction.
        ddim_steps: if set, use a strided subsequence for faster DDIM sampling.

        Deterministic DDIM (eta=0) update, correct for ANY stride between
        consecutive timesteps -- not just adjacent t -> t-1. An earlier
        version reused the single-step DDPM formula (self.alphas[t],
        self.betas[t], self.posterior_variance[t]) at every strided step
        regardless of how big the actual jump was; with ddim_steps=50 that
        formula is calibrated for a stride of 1 but was being applied to
        strides of 20, removing far too little noise per step. Confirmed by
        an actual run: output was indistinguishable from pure static (PSNR
        *dropped* from the blurry baseline). This version only depends on
        alpha_bar at the two endpoints of each jump (t and t_prev), which is
        correct regardless of stride.
        """
        # blurry arrives as [0,1] physical (dataset.py's convention, and what
        # forward_model.apply/the DPS residual must compare against). x_t
        # lives in the internal [-1,1] convention throughout, matching
        # training_loss -- rescale at the two boundaries (model input,
        # forward_model input) rather than changing what callers pass in.
        device = self.device
        blurry_scaled = blurry * 2 - 1
        x_t = torch.randn(shape, device=device)
        timesteps = list(reversed(range(self.T)))
        if ddim_steps is not None:
            timesteps = list(reversed(range(0, self.T, self.T // ddim_steps)))

        for i, t_val in enumerate(timesteps):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            t_prev_val = timesteps[i + 1] if i + 1 < len(timesteps) else -1

            if forward_model is not None:
                x_t = x_t.detach().requires_grad_(True)
                pred_noise = model(x_t, blurry_scaled, t)
                x0_hat = self._predict_x0(x_t, t, pred_noise)
                x0_hat_physical = ((x0_hat + 1) / 2).clamp(0, 1)
                simulated = forward_model.apply(x0_hat_physical)
                residual = F.mse_loss(simulated, blurry)
                grad = torch.autograd.grad(residual, x_t)[0]
                pred_noise = pred_noise.detach()
                x0_hat_clamped = (x0_hat_physical.detach() * 2 - 1)
            else:
                with torch.no_grad():
                    pred_noise = model(x_t, blurry_scaled, t)
                    x0_hat = self._predict_x0(x_t, t, pred_noise)
                    x0_hat_clamped = x0_hat.clamp(-1, 1)
                grad = 0.0

            with torch.no_grad():
                alpha_bar_prev = (
                    self.alphas_cumprod[t_prev_val] if t_prev_val >= 0
                    else torch.tensor(1.0, device=device)
                )
                dir_xt = torch.sqrt(1 - alpha_bar_prev) * pred_noise
                x_t = torch.sqrt(alpha_bar_prev) * x0_hat_clamped + dir_xt
                if forward_model is not None:
                    x_t = x_t - guidance_scale * grad

        return ((x_t + 1) / 2).clamp(0, 1)
