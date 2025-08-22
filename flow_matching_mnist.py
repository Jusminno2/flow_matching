#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal Flow Matching (CFM) for MNIST image generation (PyTorch, CPU/GPU).
- Trains a velocity field v_theta(x_t, t) with CFM loss.
- Samples images by integrating dx/dt = v_theta(x,t) from noise to data.
Usage:
  # Train (saves checkpoints under ./checkpoints)
  python flow_matching_mnist.py --train --epochs 10 --batch_size 128 --device cuda
  # Sample (reads latest checkpoint, writes to ./samples)
  python flow_matching_mnist.py --sample --n_samples 64 --steps 200 --device cuda
"""

import os
import math
import argparse
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

# ---------------------
# Utilities
# ---------------------

def exists(x):
    return x is not None

def default(val, d):
    return val if exists(val) else d

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Standard sinusoidal embedding for scalar t in [0,1].
    t: (B,)
    returns: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(math.log(1.), math.log(1000.), steps=half, device=t.device)
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0,1))
    return emb

# ---------------------
# Simple UNet-like velocity network
# ---------------------

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(t_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        # inject time
        temb = self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = h + temb
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SimpleUNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim*2),
            nn.SiLU(),
            nn.Linear(t_dim*2, t_dim),
        )

        # Down
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.rb1 = ResidualBlock(base_ch, base_ch, t_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch*2, 4, stride=2, padding=1)  # 28->14
        self.rb2 = ResidualBlock(base_ch*2, base_ch*2, t_dim)
        self.down2 = nn.Conv2d(base_ch*2, base_ch*4, 4, stride=2, padding=1)  # 14->7
        self.rb3 = ResidualBlock(base_ch*4, base_ch*4, t_dim)

        # Mid
        self.mid = ResidualBlock(base_ch*4, base_ch*4, t_dim)

        # Up
        self.up1 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 4, stride=2, padding=1)  # 7->14
        self.rb4 = ResidualBlock(base_ch*2, base_ch*2, t_dim)
        self.up2 = nn.ConvTranspose2d(base_ch*2, base_ch, 4, stride=2, padding=1)    # 14->28
        self.rb5 = ResidualBlock(base_ch, base_ch, t_dim)

        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, in_ch, 3, padding=1)

    def forward(self, x, t):
        # t: (B,) in [0,1], embed
        t_emb = sinusoidal_time_embedding(t, self.t_dim)
        t_emb = self.time_mlp(t_emb)

        h = self.in_conv(x)
        h = self.rb1(h, t_emb)
        h = self.down1(h)
        h = self.rb2(h, t_emb)
        h = self.down2(h)
        h = self.rb3(h, t_emb)

        h = self.mid(h, t_emb)

        h = self.up1(h)
        h = self.rb4(h, t_emb)
        h = self.up2(h)
        h = self.rb5(h, t_emb)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)  # velocity field (same shape as x)

# ---------------------
# Flow Matching core
# ---------------------

@dataclass
class FMConfig:
    lr: float = 2e-4
    epochs: int = 10
    batch_size: int = 128
    num_workers: int = 4
    t_dim: int = 128
    base_ch: int = 64
    save_dir: str = "./checkpoints"
    sample_dir: str = "./samples"
    steps: int = 200   # sampling steps
    device: str = "cuda"
    seed: int = 42

def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_dataloaders(batch_size: int, num_workers: int) -> DataLoader:
    tfm = transforms.Compose([
        transforms.ToTensor(),                 # [0,1]
        transforms.Normalize((0.5,), (0.5,))   # -> [-1,1]
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    return train_loader

def sample_t(batch: int, device: torch.device) -> torch.Tensor:
    return torch.rand(batch, device=device)  # U(0,1)

def cfm_training_step(model: nn.Module, x1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    x1: data sample in [-1,1], shape (B,1,28,28)
    CFM pairs: x0 ~ N(0, I) (or uniform in [-1,1]); here use standard normal, scaled to match data range.
    Mix: x_t = (1 - t) * x0 + t * x1; target velocity u(x_t,t) = x1 - x0 (constant in t).
    Loss: E[ || v_theta(x_t, t) - (x1 - x0) ||^2 ]
    """
    B = x1.size(0)
    device = x1.device
    # noise x0 ~ N(0,1) then clamp to [-1,1] statistically not necessary, keep as is
    x0 = torch.randn_like(x1)
    t = sample_t(B, device)  # (B,)
    # mix
    x_t = (1.0 - t.view(B,1,1,1)) * x0 + t.view(B,1,1,1) * x1
    # target velocity
    u = x1 - x0
    # predict velocity
    v = model(x_t, t)
    loss = F.mse_loss(v, u)
    return loss, x_t, v

@torch.no_grad()
def euler_sampler(model: nn.Module, cfg: FMConfig, n_samples: int = 64, steps: int = 200) -> torch.Tensor:
    """
    Integrate from t=0 -> 1:
    dx/dt = v_theta(x,t)
    Euler method: x_{k+1} = x_k + v_theta(x_k, t_k) * dt
    Initialize x_0 ~ N(0,1)
    """
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    model.eval().to(device)
    x = torch.randn(n_samples, 1, 28, 28, device=device)
    ts = torch.linspace(0., 1., steps+1, device=device)
    dt = ts[1] - ts[0]
    for k in range(steps):
        t_k = torch.full((n_samples,), ts[k].item(), device=device)
        v = model(x, t_k)
        x = x + v * dt
    # clamp to [-1,1]
    x = x.clamp(-1., 1.)
    return x

def save_checkpoint(model: nn.Module, opt: torch.optim.Optimizer, step: int, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"fm_mnist_step{step}.pt")
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": step
    }, path)
    print(f"[ckpt] saved to {path}")

def latest_checkpoint(save_dir: str):
    if not os.path.isdir(save_dir):
        return None
    cands = [f for f in os.listdir(save_dir) if f.startswith("fm_mnist_step") and f.endswith(".pt")]
    if not cands:
        return None
    cands.sort(key=lambda x: int(x.split("step")[-1].split(".")[0]))
    return os.path.join(save_dir, cands[-1])

def train(cfg: FMConfig):
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    print(f"[device] {device}")

    train_loader = get_dataloaders(cfg.batch_size, cfg.num_workers)
    model = SimpleUNet(in_ch=1, base_ch=cfg.base_ch, t_dim=cfg.t_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    global_step = 0
    model.train()
    for epoch in range(cfg.epochs):
        for x1, _ in train_loader:
            x1 = x1.to(device)  # [-1,1]
            loss, x_t, v = cfm_training_step(model, x1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if global_step % 100 == 0:
                print(f"[epoch {epoch}] step {global_step} | loss: {loss.item():.4f}")
            if global_step % 1000 == 0 and global_step > 0:
                save_checkpoint(model, opt, global_step, cfg.save_dir)
            global_step += 1

        # save once per epoch
        save_checkpoint(model, opt, global_step, cfg.save_dir)

    print("[train] done.")

def sample(cfg: FMConfig, n_samples: int, steps: int):
    ckpt_path = latest_checkpoint(cfg.save_dir)
    if ckpt_path is None:
        raise FileNotFoundError("No checkpoint found. Train first with --train.")
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    print(f"[device] {device} | loading {ckpt_path}")
    model = SimpleUNet(in_ch=1, base_ch=cfg.base_ch, t_dim=cfg.t_dim).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model"])

    imgs = euler_sampler(model, cfg, n_samples=n_samples, steps=steps)
    # denormalize to [0,1]
    imgs = (imgs + 1.0) * 0.5
    os.makedirs(cfg.sample_dir, exist_ok=True)
    grid = utils.make_grid(imgs, nrow=int(math.sqrt(n_samples)), padding=2)
    out_path = os.path.join(cfg.sample_dir, f"samples_steps{steps}.png")
    utils.save_image(grid, out_path)
    print(f"[sample] saved {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run training loop")
    parser.add_argument("--sample", action="store_true", help="Run sampling")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--steps", type=int, default=200, help="sampling steps")
    parser.add_argument("--n_samples", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--base_ch", type=int, default=64)
    parser.add_argument("--t_dim", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--sample_dir", type=str, default="./samples")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = FMConfig(
        lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
        num_workers=args.num_workers, t_dim=args.t_dim, base_ch=args.base_ch,
        save_dir=args.save_dir, sample_dir=args.sample_dir,
        steps=args.steps, device=args.device, seed=args.seed
    )

    if args.train:
        train(cfg)
    if args.sample:
        sample(cfg, n_samples=args.n_samples, steps=args.steps)
    if not args.train and not args.sample:
        print("Specify --train and/or --sample. See header docstring for usage.")

if __name__ == "__main__":
    main()
