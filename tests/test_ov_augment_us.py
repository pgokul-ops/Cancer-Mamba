"""Unit and leakage tests for OV-Augment-US."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.augmentation.conventional_2d import apply_conventional_2d
from src.augmentation.mixup_2d import apply_mixup_2d, soft_cross_entropy_loss
from src.data.dataset import CLASSES, UltrasoundTensorDataset
from src.evaluation.metrics_5class import compute_5class_metrics
from src.generators.latent_diffusion_2d import LatentDiffusion2D
from src.generators.latent_unet2d import LatentUNet2D
from src.generators.rectified_flow_2d import RectifiedFlow2D
from src.generators.vae2d import SpatialVAE2D
from src.models.classifiers_2d import ResNet18Classifier, TinyCNN2D, get_param_count
from src.training.generator_trainer_2d import LatentGenTrainer2D, VAETrainer2D
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer_2d import OVTrainer2D

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_split_manifest_integrity():
    m_path = REPO_ROOT / "data" / "splits" / "manifest_us_v1.json"
    if not m_path.exists():
        return
    m = json.loads(m_path.read_text())
    entries = m["entries"]
    assert len(entries) == 2284
    assert len({e["byte_sha256"] for e in entries}) == 2284

    fams_by_split = {"train": set(), "val": set(), "test": set()}
    for e in entries:
        fams_by_split[e["split"]].add(e["family_id"])
        if e["in_train_25pct"]:
            assert e["split"] == "train"

    assert fams_by_split["train"].isdisjoint(fams_by_split["val"])
    assert fams_by_split["train"].isdisjoint(fams_by_split["test"])
    assert fams_by_split["val"].isdisjoint(fams_by_split["test"])


def test_classifiers_and_trainer_resume(tmp_path: Path):
    x = torch.rand(8, 1, 224, 224)
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])

    m_tiny = TinyCNN2D(in_channels=1, num_classes=5)
    m_res = ResNet18Classifier(num_classes=5, pretrained=False)
    assert m_tiny(x).shape == (8, 5)
    assert m_res(x).shape == (8, 5)
    assert get_param_count(m_tiny) > 0 and get_param_count(m_res) > 0

    ds = UltrasoundTensorDataset(x, y.tolist(), [f"id_{i}" for i in range(8)], [f"fam_{i}" for i in range(8)])
    sampler = ResumableShuffleSampler(len(ds), base_seed=42)
    loader = DataLoader(ds, batch_size=4, sampler=sampler)
    tr = OVTrainer2D(m_tiny, device=torch.device("cpu"), use_amp=False, mixup_alpha=0.2)
    ckpt = tmp_path / "cls.pt"
    st1 = tr.fit(loader, max_optimizer_steps=2, checkpoint_path=ckpt, resume=False)
    assert st1["optimizer_steps"] == 2 and ckpt.exists()
    st2 = tr.fit(loader, max_optimizer_steps=4, checkpoint_path=ckpt, resume=True)
    assert st2["optimizer_steps"] == 4

    ev = tr.evaluate(DataLoader(ds, batch_size=4, shuffle=False))
    assert 0.0 <= ev["macro_f1"] <= 1.0 and len(ev["confusion_matrix"]) == 5


def test_conventional_and_mixup_2d():
    rng = np.random.default_rng(42)
    x = torch.rand(1, 224, 224)
    x_aug = apply_conventional_2d(x, rng)
    assert x_aug.shape == (1, 224, 224)
    assert 0.0 <= float(x_aug.min()) and float(x_aug.max()) <= 1.0

    xb = torch.rand(4, 1, 224, 224)
    yb = torch.tensor([0, 1, 2, 3])
    xm, ym = apply_mixup_2d(xb, yb, alpha=0.2, num_classes=5, rng=rng)
    assert xm.shape == xb.shape and ym.shape == (4, 5)
    assert torch.allclose(ym.sum(dim=1), torch.ones(4))
    loss = soft_cross_entropy_loss(torch.randn(4, 5, requires_grad=True), ym)
    assert torch.isfinite(loss)


def test_vae2d_diffusion_and_flow_math(tmp_path: Path):
    vae = SpatialVAE2D(in_channels=1, latent_channels=8)
    x = torch.rand(2, 1, 224, 224)
    x_hat, mu, logvar, z = vae(x)
    assert x_hat.shape == (2, 1, 224, 224)
    assert mu.shape == (2, 8, 28, 28) and logvar.shape == (2, 8, 28, 28)

    u_diff = LatentUNet2D(latent_channels=8, base_channels=64, channel_mults=(1, 2), num_classes=5)
    u_flow = LatentUNet2D(latent_channels=8, base_channels=64, channel_mults=(1, 2), num_classes=5)
    assert get_param_count(u_diff) == get_param_count(u_flow)

    diff = LatentDiffusion2D(u_diff, num_timesteps=1000)
    y = torch.tensor([0, 1])
    assert torch.isfinite(diff.training_loss(z.detach(), y))
    s_diff = diff.ddim_sample(2, y, latent_shape=(8, 28, 28), num_steps=5)
    assert s_diff.shape == (2, 8, 28, 28)

    # Constant velocity field recovery for Euler & Heun
    class ConstV(torch.nn.Module):
        def forward(self, z_in, t_in, y_in):
            return torch.full_like(z_in, 1.5)

    rf_const = RectifiedFlow2D(ConstV())
    z0 = torch.ones(2, 8, 28, 28)
    assert torch.allclose(rf_const.sample_ode(2, y, num_steps=10, method="euler", z_init=z0), z0 + 1.5, atol=1e-5)
    assert torch.allclose(rf_const.sample_ode(2, y, num_steps=5, method="heun", z_init=z0), z0 + 1.5, atol=1e-5)

    # VAE & Flow trainer checkpoint resume
    ds_v = UltrasoundTensorDataset(x, [0, 1], ["a", "b"], ["f0", "f1"])
    vt = VAETrainer2D(vae, torch.device("cpu"), use_amp=False)
    vckpt = tmp_path / "vae.pt"
    vt.fit(DataLoader(ds_v, batch_size=2), max_steps=1, checkpoint_path=vckpt)
    assert vt.fit(DataLoader(ds_v, batch_size=2), max_steps=2, checkpoint_path=vckpt)["steps"] == 2

    rf = RectifiedFlow2D(u_flow)
    gt = LatentGenTrainer2D(rf, torch.device("cpu"), use_amp=False)
    fckpt = tmp_path / "flow.pt"
    ds_z = torch.utils.data.TensorDataset(z.detach(), y)
    gt.fit(DataLoader(ds_z, batch_size=2), max_steps=1, checkpoint_path=fckpt)
    assert gt.fit(DataLoader(ds_z, batch_size=2), max_steps=2, checkpoint_path=fckpt)["steps"] == 2


def test_hierarchical_mamba_2d_shapes_windows_grads_and_resume(tmp_path: Path):
    from src.models.hierarchical_mamba_2d import HierarchicalMamba2D, window_partition2d, window_reverse2d

    # 1. Exact window partition/reverse round-trip and token order
    grid = torch.arange(2 * 28 * 28 * 4, dtype=torch.float32).reshape(2, 28, 28, 4)
    wins, gw = window_partition2d(grid, window_size=2)
    assert wins.shape == (2 * 196, 4, 4) and gw == (14, 14)
    # First window of batch 0 must hold top-left 2x2 tokens in row-major order
    assert torch.equal(wins[0, 0], grid[0, 0, 0])
    assert torch.equal(wins[0, 1], grid[0, 0, 1])
    assert torch.equal(wins[0, 2], grid[0, 1, 0])
    assert torch.equal(wins[0, 3], grid[0, 1, 1])
    rev = window_reverse2d(wins, window_size=2, grid_windows=gw, b=2, orig_shape=(28, 28))
    assert torch.equal(rev, grid)

    # 2. Forward shapes & finite non-zero gradients
    model = HierarchicalMamba2D(in_channels=1, num_classes=5)
    x = torch.rand(4, 1, 224, 224)
    y = torch.tensor([0, 1, 2, 3])
    g = model.patch_embed(x, return_grid=True)
    assert g.shape == (4, 28, 28, 128)
    reg = model.token_reduction(model.local_stage(g))
    assert reg.shape == (4, 196, 128)
    logits = model(x)
    assert logits.shape == (4, 5)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0.0

    # 3. Checkpoint resume via OVTrainer2D
    ds = UltrasoundTensorDataset(x, y.tolist(), [f"id_{i}" for i in range(4)], [f"fam_{i}" for i in range(4)])
    sampler = ResumableShuffleSampler(len(ds), base_seed=42)
    loader = DataLoader(ds, batch_size=2, sampler=sampler)
    tr = OVTrainer2D(model, device=torch.device("cpu"), lr=1e-3 if False else 0.001, use_amp=False) if False else OVTrainer2D(model, device=torch.device("cpu"), learning_rate=0.001, weight_decay=0.0001, use_amp=False)
    ckpt = tmp_path / "mamba2d.pt"
    assert tr.fit(loader, max_optimizer_steps=1, checkpoint_path=ckpt, resume=False)["optimizer_steps"] == 1
    assert tr.fit(loader, max_optimizer_steps=2, checkpoint_path=ckpt, resume=True)["optimizer_steps"] == 2


