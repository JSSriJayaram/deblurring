"""
Train the conditional diffusion deblurring model for one blur level.

Usage:
    python train_diffusion.py --level 5 --data_root G:\\jayaram\\data --epochs 200

Checkpoints are saved as diffusion_level{N}_best.pt / _last.pt, with the
same kind of metadata dict pattern as unet_level{N}_best.pt in the
existing pipeline (model state + loss history), so eval scripts can be
written the same way.
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader

from dataset import HDCDiffusionDataset
from diffusion_model import ConditionalUNet
from gaussian_diffusion import GaussianDiffusion


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--level', type=int, required=True)
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--ckpt_dir', type=str, default='./checkpoints')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--patch_size', type=int, default=256)
    p.add_argument('--resume', type=str, default=None)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    ds = HDCDiffusionDataset(args.data_root, args.level, patch_size=args.patch_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                     num_workers=2, drop_last=True)
    print(f"level {args.level}: {len(ds)} real pairs")

    model = ConditionalUNet().to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    best_loss = float('inf')
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_loss = ckpt.get('best_loss', best_loss)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        for blurry, sharp in dl:
            blurry, sharp = blurry.to(device), sharp.to(device)
            t = torch.randint(0, args.timesteps, (sharp.shape[0],), device=device)

            loss = diffusion.training_loss(model, sharp, blurry, t)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            running += loss.item()

        avg = running / len(dl)
        print(f"epoch {epoch+1}/{args.epochs}  loss={avg:.5f}")

        ckpt = {
            'model': model.state_dict(),
            'optimizer': opt.state_dict(),
            'epoch': epoch,
            'loss': avg,
            'best_loss': min(best_loss, avg),
            'level': args.level,
            'timesteps': args.timesteps,
        }
        torch.save(ckpt, os.path.join(args.ckpt_dir, f'diffusion_level{args.level}_last.pt'))
        if avg < best_loss:
            best_loss = avg
            torch.save(ckpt, os.path.join(args.ckpt_dir, f'diffusion_level{args.level}_best.pt'))
            print(f"  new best ({best_loss:.5f}) saved")


if __name__ == '__main__':
    main()
