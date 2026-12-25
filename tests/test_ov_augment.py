"""
tests/test_ov_augment.py

Comprehensive local unit & integration tests for OV-Augment using synthetic fixtures only.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_baseline import validate_config
from src.augmentation.conventional import (
    Conventional3DAugmentor,
    IdentityAugmentor,
    ReplicationControlAugmentor,
)
from src.augmentation.mixup import Mixup3D
from src.data.dataset import OVAugmentDataset
from src.data.manifest import (
    ManifestEntry,
    build_fold_manifest,
    compute_manifest_checksum,
    save_manifest,
    verify_no_leakage,
)
from src.evaluation.metrics import evaluate_predictions
from src.generators.base import (
    LatentDiffusion3DAugmentorStub,
    RectifiedFlow3DAugmentorStub,
    VAE3DAugmentorStub,
)
from src.models.tiny_cnn3d import TinyCNN3D, get_model_param_count
from src.training.sampler import ResumableShuffleSampler
from src.training.trainer import OVTrainer
from src.utils.reproducibility import set_deterministic_seed


def _create_synthetic_fixture(tmp_path: Path):
    """Creates synthetic (1, 80, 80, 80) volumes, patient_index.json, and folds_v1.json."""
    vols_dir = tmp_path / "volumes"
    vols_dir.mkdir(parents=True, exist_ok=True)
    patient_index = {}
    patient_to_fold = {}

    for i in range(10):
        pid = f"SYN_P{i:02d}"
        fold = i % 2  # 0 or 1
        label = i % 2
        patient_to_fold[pid] = fold
        vols = []
        for v_idx in range(2):
            vid = f"S{i}_{v_idx}"
            vp = vols_dir / f"{pid}_{vid}.pt"
            t = torch.rand(1, 80, 80, 80, dtype=torch.float32)
            torch.save({"volume": t}, vp)
            vols.append({"study_id": f"S{i}", "series_id": f"{v_idx}", "cached_path": str(vp)})
        patient_index[pid] = {"label_v2": label, "fold": fold, "volumes": vols}

    pi_path = tmp_path / "patient_index.json"
    sp_path = tmp_path / "folds_v1.json"
    pi_path.write_text(json.dumps(patient_index))
    sp_path.write_text(json.dumps({"patient_to_fold": patient_to_fold}))
    return pi_path, sp_path


def test_manifest_and_leakage_guards(tmp_path: Path):
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])
    assert len(entries) == 20
    cs1 = compute_manifest_checksum(entries)
    cs2 = compute_manifest_checksum(list(reversed(entries)))
    assert cs1 == cs2

    meta = save_manifest(entries, tmp_path / "out", stem="test_manifest")
    assert Path(meta["json_path"]).exists() and Path(meta["csv_path"]).exists()

    # 1. Patient overlap between train and val must fail
    bad_overlap = list(entries)
    bad_overlap.append(ManifestEntry("BAD_1", "SYN_P00", ["S0_0"], 1, "train", 0.0, False, "A0", {}))
    with pytest.raises(ValueError, match="overlap"):
        verify_no_leakage(bad_overlap)

    # 2. Synthetic volume in val split must fail
    bad_synth_val = list(entries)
    bad_synth_val.append(ManifestEntry("BAD_2", None, [], 0, "val", 1.0, True, "A1", {}))
    with pytest.raises(ValueError, match="Synthetic volume"):
        verify_no_leakage(bad_synth_val)

    # 3. Synthetic volume derived from val volume must fail
    bad_prov = list(entries)
    bad_prov.append(ManifestEntry("BAD_3", None, ["S0_0"], 1, "train", 0.0, True, "A1", {}))
    with pytest.raises(ValueError, match="derived from eval"):
        verify_no_leakage(bad_prov)

    # 4. Missing label must fail
    bad_label = list(entries)
    bad_label.append(ManifestEntry("BAD_4", "UNLABELED_P", ["U_0"], 1, "train", None, False, "A0", {}))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid label"):
        verify_no_leakage(bad_label)


def test_dataset_dimensions_and_val_transform_guard(tmp_path: Path):
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])

    with pytest.raises(ValueError, match="LEAKAGE GUARD"):
        OVAugmentDataset(entries, split="val", transform=lambda x: x)

    train_ds = OVAugmentDataset(entries, split="train", preload=True)
    vol, label, pid, vid = train_ds[0]
    assert vol.shape == (1, 80, 80, 80)
    assert vol.dtype == torch.float32
    assert float(label) in (0.0, 1.0)


def test_augmentation_reproducibility_and_expansion(tmp_path: Path):
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])

    a0 = IdentityAugmentor()
    x = torch.rand(1, 80, 80, 80)
    out0, _ = a0.apply(x, np.random.default_rng(1))
    assert torch.equal(x, out0)

    a1 = Conventional3DAugmentor()
    out1_a, p_a = a1.apply(x, np.random.default_rng(123))
    out1_b, p_b = a1.apply(x, np.random.default_rng(123))
    assert out1_a.shape == (1, 80, 80, 80)
    assert 0.0 <= float(out1_a.min()) and float(out1_a.max()) <= 1.0
    assert torch.allclose(out1_a, out1_b)
    assert p_a == p_b

    expanded = a1.expand_fold_offline(entries, expansion_factor=2, out_dir=tmp_path / "aug", seed=42)
    train_expanded = [e for e in expanded if e.split == "train"]
    val_expanded = [e for e in expanded if e.split == "val"]
    assert len(train_expanded) == 20  # 10 original train volumes * 2x
    assert len(val_expanded) == 10    # val untouched

    mixup = Mixup3D(alpha=0.2, seed=42)
    mx, my = mixup(torch.rand(4, 1, 80, 80, 80), torch.tensor([[0.0], [1.0], [0.0], [1.0]]))
    assert mx.shape == (4, 1, 80, 80, 80) and my.shape == (4, 1)

    for stub in (VAE3DAugmentorStub(), LatentDiffusion3DAugmentorStub(), RectifiedFlow3DAugmentorStub()):
        with pytest.raises(NotImplementedError):
            stub.fit([], 0, tmp_path)


def test_tiny_cnn3d_forward_backward():
    model = TinyCNN3D(in_channels=1, num_classes=1, base_channels=8, dropout=0.2)
    assert get_model_param_count(model) == 73097
    x = torch.randn(2, 1, 80, 80, 80, requires_grad=True)
    logits = model(x)
    assert logits.shape == (2, 1)
    logits.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()


def test_metrics_and_interrupted_training_resume(tmp_path: Path):
    preds = [
        {"patient_id": "P1", "volume_id": "V1", "logit": 2.0, "label": 1},
        {"patient_id": "P1", "volume_id": "V2", "logit": 1.0, "label": 1},
        {"patient_id": "P2", "volume_id": "V3", "logit": -2.0, "label": 0},
    ]
    res = evaluate_predictions(preds)
    assert res["patient_level"]["roc_auc"] == 1.0
    assert res["patient_level"]["brier_score"] is not None
    assert len(res["patient_table"]) == 2
    assert len(res["volume_table"]) == 3

    # Interrupted training & resume test
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])
    ds = OVAugmentDataset(entries, split="train", preload=True)
    loader = DataLoader(ds, batch_size=5, shuffle=False)

    set_deterministic_seed(7)
    m1 = TinyCNN3D()
    t1 = OVTrainer(m1, device=torch.device("cpu"), use_amp=False)
    ckpt_path = tmp_path / "ckpt.pt"
    s1 = t1.fit(loader, max_optimizer_steps=2, checkpoint_path=ckpt_path, resume=False)
    assert s1["optimizer_steps"] == 2
    s2 = t1.fit(loader, max_optimizer_steps=4, checkpoint_path=ckpt_path, resume=True)
    assert s2["optimizer_steps"] == 4


def test_config_validation():
    for cfg_name in ["baseline_a0.yaml", "smoke_fold0.yaml", "conventional_a1.yaml"]:
        cfg = yaml.safe_load((REPO_ROOT / "configs" / cfg_name).read_text())
        validate_config(cfg)


def test_shuffled_mid_epoch_resume_and_nested_a1_a0r(tmp_path: Path):
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])

    # A0-R zero-copy replication (2x, 4x, 8x)
    rep = ReplicationControlAugmentor()
    e2 = rep.expand_manifest_zero_copy(entries, 2)
    e4 = rep.expand_manifest_zero_copy(entries, 4)
    assert len([e for e in e2 if e.split == "train"]) == 20
    assert len([e for e in e4 if e.split == "train"]) == 40
    assert all(not e.is_synthetic for e in e4)

    # A1 nested manifest (2x subset of 4x subset of 8x)
    a1 = Conventional3DAugmentor()
    n2 = a1.build_nested_manifest(entries, 2, aug_seed=1000)
    n4 = a1.build_nested_manifest(entries, 4, aug_seed=1000)
    n2_ids = [e.volume_id for e in n2 if e.split == "train"]
    n4_ids = [e.volume_id for e in n4 if e.split == "train"]
    assert n4_ids[:len(n2_ids)] == n2_ids

    # Shuffled mid-epoch resume parity on CPU WITH Dropout=0.2 (isolated DataLoader generator)
    ds = OVAugmentDataset(entries, split="train", preload=True)
    set_deterministic_seed(99)
    m_unint = TinyCNN3D(dropout=0.2)
    t_unint = OVTrainer(m_unint, device=torch.device("cpu"), use_amp=False)
    l_unint = DataLoader(ds, batch_size=4, sampler=ResumableShuffleSampler(len(ds), base_seed=99), generator=torch.Generator().manual_seed(99))
    t_unint.fit(l_unint, max_optimizer_steps=4, resume=False)

    set_deterministic_seed(99)
    m_res = TinyCNN3D(dropout=0.2)
    t_res = OVTrainer(m_res, device=torch.device("cpu"), use_amp=False)
    l_res = DataLoader(ds, batch_size=4, sampler=ResumableShuffleSampler(len(ds), base_seed=99), generator=torch.Generator().manual_seed(99))
    ckpt = tmp_path / "shuf_ckpt.pt"
    t_res.fit(l_res, max_optimizer_steps=4, checkpoint_path=ckpt, resume=False, stop_after_steps=2)
    t_res.fit(l_res, max_optimizer_steps=4, checkpoint_path=ckpt, resume=True)

    max_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_unint.parameters(), m_res.parameters())
    )
    assert max_diff == 0.0


def test_mixup_interpolation_diagnostics_and_resume(tmp_path: Path):
    # 1. Interpolation correctness, dtype, device, soft-label BCEWithLogitsLoss
    x = torch.zeros(4, 1, 80, 80, 80, dtype=torch.float32)
    x[0] = 1.0
    y = torch.tensor([[1.0], [0.0], [0.0], [1.0]], dtype=torch.float32)
    m1 = Mixup3D(alpha=0.2, seed=123)
    m2 = Mixup3D(alpha=0.2, seed=123)
    mx1, my1 = m1(x, y)
    mx2, my2 = m2(x, y)
    assert mx1.shape == (4, 1, 80, 80, 80) and mx1.dtype == torch.float32
    assert my1.shape == (4, 1) and my1.dtype == torch.float32
    assert torch.allclose(mx1, mx2) and torch.allclose(my1, my2)
    assert float(my1.min()) >= 0.0 and float(my1.max()) <= 1.0

    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.6]))
    loss = crit(torch.zeros_like(my1), my1)
    assert torch.isfinite(loss)

    diag = m1.get_diagnostics()
    assert diag["total_pairs"] == 4
    assert abs(diag["same_class_fraction"] + diag["cross_class_fraction"] - 1.0) < 1e-6

    # 2. Endpoint behaviour (alpha -> tiny gives lambda near 0 or 1)
    m_ep = Mixup3D(alpha=1e-4, seed=7)
    _, _ = m_ep(x, y)
    lam = m_ep.lambdas[0]
    assert lam < 0.01 or lam > 0.99

    # 3. Checkpoint recovery with Mixup3D + Dropout=0.2 + ResumableShuffleSampler
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])
    ds = OVAugmentDataset(entries, split="train", preload=True)

    set_deterministic_seed(55)
    m_u = TinyCNN3D(dropout=0.2)
    t_u = OVTrainer(m_u, device=torch.device("cpu"), use_amp=False)
    l_u = DataLoader(ds, batch_size=4, sampler=ResumableShuffleSampler(len(ds), base_seed=55), generator=torch.Generator().manual_seed(55))
    mix_u = Mixup3D(alpha=0.2, seed=55)
    t_u.fit(l_u, max_optimizer_steps=4, resume=False, batch_transform=mix_u)

    set_deterministic_seed(55)
    m_r = TinyCNN3D(dropout=0.2)
    t_r = OVTrainer(m_r, device=torch.device("cpu"), use_amp=False)
    l_r = DataLoader(ds, batch_size=4, sampler=ResumableShuffleSampler(len(ds), base_seed=55), generator=torch.Generator().manual_seed(55))
    mix_r = Mixup3D(alpha=0.2, seed=55)
    ckpt = tmp_path / "mix_ckpt.pt"
    t_r.fit(l_r, max_optimizer_steps=4, checkpoint_path=ckpt, resume=False, stop_after_steps=2, batch_transform=mix_r)
    t_r.fit(l_r, max_optimizer_steps=4, checkpoint_path=ckpt, resume=True, batch_transform=mix_r)

    assert mix_u.lambdas == mix_r.lambdas
    max_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(m_u.parameters(), m_r.parameters()))
    assert max_diff == 0.0


def test_spatial_vae3d_and_latent_interpolation(tmp_path: Path):
    from src.generators.latent_dataset import LatentNormalizer
    from src.generators.latent_interpolation import build_a3_nested_interpolation, build_a3r_reconstruction_manifest
    from src.generators.vae3d import SpatialVAE3D
    from src.generators.vae_trainer import VAETrainer, compute_vae_losses

    vae = SpatialVAE3D(in_channels=1, latent_channels=8)
    cfg = vae.get_config()
    assert cfg["latent_shape"] == [8, 10, 10, 10]
    x = torch.rand(2, 1, 80, 80, 80)
    x_hat, mu, logvar = vae(x)
    assert x_hat.shape == (2, 1, 80, 80, 80)
    assert mu.shape == (2, 8, 10, 10, 10)
    assert logvar.shape == (2, 8, 10, 10, 10)
    assert 0.0 <= float(x_hat.min()) and float(x_hat.max()) <= 1.0

    loss, rec, kl = compute_vae_losses(x, x_hat, mu, logvar, beta=0.01)
    assert torch.isfinite(loss) and torch.isfinite(rec) and torch.isfinite(kl)

    # LatentNormalizer round-trip
    norm = LatentNormalizer.from_latents(mu.detach())
    z_n = norm.normalize(mu.detach())
    z_rec = norm.denormalize(z_n)
    assert torch.allclose(mu.detach(), z_rec, atol=1e-5)

    # Fold-isolated A3-R & A3 nested interpolation on synthetic fixture
    pi_path, sp_path = _create_synthetic_fixture(tmp_path)
    entries = build_fold_manifest(pi_path, sp_path, val_folds=[0])
    train_entries = [e for e in entries if e.split == "train"]

    ds = OVAugmentDataset(entries, split="train", preload=True)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    vt = VAETrainer(vae, device=torch.device("cpu"), use_amp=False, kl_warmup_steps=2)
    ckpt = tmp_path / "vae_ckpt.pt"
    vt.fit(loader, max_steps=2, checkpoint_path=ckpt, resume=False)
    assert ckpt.exists()

    a3r = build_a3r_reconstruction_manifest(entries, vae, torch.device("cpu"), tmp_path / "a3r", "vae_test", tmp_path)
    assert len([e for e in a3r if e.split == "train"]) == 2 * len(train_entries)

    latents = torch.randn(len(train_entries), 8, 10, 10, 10)
    nested = build_a3_nested_interpolation(entries, latents, vae, torch.device("cpu"), tmp_path / "a3", "vae_test", aug_seed=2000, max_expansion=4)
    assert len([e for e in nested[2] if e.split == "train"]) == 2 * len(train_entries)
    assert len([e for e in nested[4] if e.split == "train"]) == 4 * len(train_entries)
    for e in nested[4]:
        if e.is_synthetic:
            assert e.patient_id is None
            assert e.augmentation_params["anchor_patient_id"] != e.augmentation_params["partner_patient_id"]


def test_latent_unet_and_diffusion_ddim(tmp_path: Path):
    from src.generators.latent_diffusion import LatentDiffusion3D
    from src.generators.latent_unet3d import LatentUNet3D
    from src.training.diffusion_trainer import DiffusionTrainer

    unet = LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2))
    cfg = unet.get_config()
    assert cfg["param_count"] > 0

    z0 = torch.randn(4, 8, 10, 10, 10)
    y = torch.tensor([0, 1, 0, 1])
    t = torch.rand(4)
    out = unet(z0, t, y)
    assert out.shape == (4, 8, 10, 10, 10)

    diff = LatentDiffusion3D(unet, num_timesteps=1000)
    loss = diff.training_loss(z0, y)
    assert torch.isfinite(loss)

    # Deterministic DDIM sampling
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    s1 = diff.ddim_sample(2, torch.tensor([0, 1]), num_steps=5, eta=0.0, generator=g1)
    s2 = diff.ddim_sample(2, torch.tensor([0, 1]), num_steps=5, eta=0.0, generator=g2)
    assert s1.shape == (2, 8, 10, 10, 10)
    assert torch.allclose(s1, s2)

    # Trainer + checkpoint recovery
    ds = torch.utils.data.TensorDataset(z0, y.float(), torch.arange(4), torch.arange(4))
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    dt = DiffusionTrainer(diff, device=torch.device("cpu"), use_amp=False)
    ckpt = tmp_path / "diff_ckpt.pt"
    st = dt.fit(loader, max_steps=2, checkpoint_path=ckpt, resume=False)
    assert st["steps"] == 2 and ckpt.exists()
    dt2 = DiffusionTrainer(LatentDiffusion3D(LatentUNet3D(), num_timesteps=1000), device=torch.device("cpu"), use_amp=False)
    s_loaded, _, _ = dt2.load_checkpoint(ckpt)
    assert s_loaded == 2


def test_rectified_flow_math_ode_and_resume(tmp_path: Path):
    from src.generators.latent_unet3d import LatentUNet3D
    from src.generators.rectified_flow import RectifiedFlow3D
    from src.training.diffusion_trainer import DiffusionTrainer

    # 1. Straight-path endpoints and target velocity
    rf = RectifiedFlow3D(LatentUNet3D(latent_channels=8, base_channels=32, channel_mults=(1, 2)))
    z_n = torch.zeros(2, 8, 10, 10, 10)
    z_d = torch.ones(2, 8, 10, 10, 10) * 3.0
    z_t0, v0 = rf.interpolate_path(z_n, z_d, torch.tensor([0.0, 0.0]))
    z_t1, _ = rf.interpolate_path(z_n, z_d, torch.tensor([1.0, 1.0]))
    assert torch.allclose(z_t0, z_n)
    assert torch.allclose(z_t1, z_d)
    assert torch.allclose(v0, z_d - z_n)

    # 2. Constant velocity field integration (Euler & Heun recover z_0 + c)
    class ConstField(torch.nn.Module):
        def forward(self, x, t, y):
            return torch.full_like(x, 2.5)

    rf_const = RectifiedFlow3D(ConstField())
    z_init = torch.ones(2, 8, 10, 10, 10)
    out_eu, d_eu = rf_const.sample_ode(2, torch.tensor([0, 1]), num_steps=10, method="euler", z_init=z_init, return_diagnostics=True)
    out_he, d_he = rf_const.sample_ode(2, torch.tensor([0, 1]), num_steps=5, method="heun", z_init=z_init, return_diagnostics=True)
    assert d_eu["nfe"] == 10 and d_he["nfe"] == 10
    assert torch.allclose(out_eu, z_init + 2.5, atol=1e-5)
    assert torch.allclose(out_he, z_init + 2.5, atol=1e-5)

    # 3. Linear-in-t field dz/dt = 2t -> Heun is exact (z(1) = z(0) + 1)
    class LinearTField(torch.nn.Module):
        def forward(self, x, t, y):
            return 2.0 * t.view(-1, 1, 1, 1, 1).expand_as(x)

    rf_lin = RectifiedFlow3D(LinearTField())
    out_lin_he = rf_lin.sample_ode(2, torch.tensor([0, 1]), num_steps=5, method="heun", z_init=torch.zeros(2, 8, 10, 10, 10))
    assert torch.allclose(out_lin_he, torch.ones(2, 8, 10, 10, 10), atol=1e-5)

    # 4. Deterministic generation + trainer checkpoint recovery
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    z0 = torch.randn(4, 8, 10, 10, 10)
    loss = rf.training_loss(z0, y)
    assert torch.isfinite(loss)

    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    s1 = rf.sample_ode(2, torch.tensor([0, 1]), num_steps=5, method="euler", generator=g1)
    s2 = rf.sample_ode(2, torch.tensor([0, 1]), num_steps=5, method="euler", generator=g2)
    assert torch.allclose(s1, s2)

    ds = torch.utils.data.TensorDataset(z0, y, torch.arange(4), torch.arange(4))
    dt = DiffusionTrainer(rf, device=torch.device("cpu"), use_amp=False)
    ckpt = tmp_path / "rf_ckpt.pt"
    st = dt.fit(DataLoader(ds, batch_size=2, shuffle=False), max_steps=2, checkpoint_path=ckpt, resume=False)
    assert st["steps"] == 2 and ckpt.exists()


def test_crop_geometry_landmark_and_p1_spec():
    from src.data.crop_geometry import (
        compute_body_foreground_coverage,
        compute_crop_box_on_original,
        compute_p1_body_box_spec,
    )

    # Synthetic 512x512x90 CT at 0.75x0.75x5.0 mm -> resampled 256x256x150
    box = compute_crop_box_on_original((512, 512, 90), (0.75, 0.75, 5.0))
    assert box["resampled_shape_zyx"] == (150, 256, 256)
    assert box["crop_fov_mm_xyz"] == [120.0, 120.0, 240.0]
    (z0, z1), (y0, y1), (x0, x1) = box["orig_crop_bounds_zyx"]
    # Center crop of 80 in 256 -> [88, 168) -> * 2.0 = [176, 336) in original X/Y
    assert abs(x0 - 176.0) < 1e-6 and abs(x1 - 336.0) < 1e-6
    assert abs(y0 - 176.0) < 1e-6 and abs(y1 - 336.0) < 1e-6

    # Synthetic body landmark: central cube inside crop vs peripheral cube outside crop
    arr = np.full((90, 512, 512), -1000.0, dtype=np.float32)
    arr[30:60, 200:300, 200:300] = 50.0  # inside central 120x120x240 mm box
    fg_in = compute_body_foreground_coverage(arr, box["orig_crop_bounds_zyx"])
    assert fg_in["body_foreground_coverage_frac"] == 1.0

    arr_out = np.full((90, 512, 512), -1000.0, dtype=np.float32)
    arr_out[30:60, 20:80, 20:80] = 50.0  # peripheral -> completely missed by center crop
    fg_out = compute_body_foreground_coverage(arr_out, box["orig_crop_bounds_zyx"])
    assert fg_out["body_foreground_coverage_frac"] == 0.0

    p1 = compute_p1_body_box_spec(arr, (0.75, 0.75, 5.0), target_shape=80)
    assert p1["p1_effective_iso_spacing_mm"] > 0.0


def test_patient_uniform_sampler():
    from collections import Counter
    from src.training.sampler import PatientUniformSampler

    # P0 has 4 volumes, P1 has 1 volume, P2 has 1 volume
    pids = ["P0", "P0", "P0", "P0", "P1", "P2"]
    s1 = PatientUniformSampler(pids, base_seed=42)
    s2 = PatientUniformSampler(pids, base_seed=42)
    s1.set_epoch_and_offset(1, 0)
    s2.set_epoch_and_offset(1, 0)
    seq1 = list(iter(s1))
    seq2 = list(iter(s2))
    assert seq1 == seq2 and len(seq1) == 3

    counts = Counter()
    for ep in range(1, 101):
        s1.set_epoch_and_offset(ep, 0)
        for idx in iter(s1):
            counts[pids[idx]] += 1
    assert counts["P0"] == counts["P1"] == counts["P2"] == 100


def test_phase10c_vectorized_auc_bootstrap_and_fold_decomposition():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from scripts.experiments.analyze_phase3 import paired_patient_bootstrap
    from scripts.experiments.analyze_phase10b_stage2 import (
        _mean_roc_auc_multi_seed,
        fast_paired_patient_bootstrap,
    )
    from scripts.experiments.analyze_phase10c import pairwise_auc_decomposition

    rng = np.random.default_rng(77)
    # 1. Ties + repeated patients + single-class bootstrap skip policy
    pids = [f"P{i:02d}" for i in range(12)]
    y = np.array([1] * 10 + [0] * 2)  # 2 negatives -> occasional single-class resamples
    c_dfs, r_dfs = [], []
    for _ in range(3):
        c_dfs.append(pd.DataFrame({"patient_id": pids, "true_label": y, "predicted_prob": np.round(rng.uniform(0, 1, 12), 1)}))
        r_dfs.append(pd.DataFrame({"patient_id": pids, "true_label": y, "predicted_prob": np.round(rng.uniform(0, 1, 12), 1)}))

    c_mat = np.stack([d["predicted_prob"].to_numpy() for d in c_dfs], axis=0)
    vec = _mean_roc_auc_multi_seed(y, c_mat)
    sk = float(np.mean([roc_auc_score(y, c_mat[s]) for s in range(3)]))
    assert abs(vec - sk) < 1e-12

    ref_b = paired_patient_bootstrap(c_dfs, r_dfs, n_boot=100, seed=123)
    fast_b = fast_paired_patient_bootstrap(c_dfs, r_dfs, n_boot=100, seed=123)
    assert ref_b["n_replicates"] < 100  # single-class resamples skipped
    for k in ("obs_cand_auc", "obs_ref_auc", "obs_delta", "boot_se", "ci_95_low", "ci_95_high", "n_replicates"):
        assert ref_b[k] == fast_b[k]

    # 2. Exact 243 / 972 / 1215 fold-pair decomposition identity
    rows = []
    fold_specs = [(0, 9, 6), (1, 9, 6), (2, 9, 5), (3, 9, 5), (4, 9, 5)]
    idx = 0
    for f, n_pos, n_neg in fold_specs:
        for lbl, cnt in [(1, n_pos), (0, n_neg)]:
            for _ in range(cnt):
                rows.append({
                    "patient_id": f"P{idx:03d}",
                    "true_label": lbl,
                    "predicted_prob": float(np.round(rng.uniform(0, 1), 2)),
                    "fold": f,
                })
                idx += 1
    dec = pairwise_auc_decomposition(pd.DataFrame(rows))
    assert dec["n_same_fold_pairs"] == 243
    assert dec["n_cross_fold_pairs"] == 972
    assert dec["n_total_pairs"] == 1215
    assert dec["max_identity_err"] < 1e-12


def test_phase10f_foreground_features_and_unseen_category_handling():
    import numpy as np
    import pandas as pd
    from scripts.experiments.run_phase10f import (
        M1_CAT_COLS,
        M1_NUM_COLS,
        extract_foreground_image_features,
        fit_eval_oof,
    )

    # 1. Foreground features ignore zero-padding size
    v_small_pad = np.zeros((80, 80, 80), dtype=np.float32)
    v_large_pad = np.zeros((80, 80, 80), dtype=np.float32)
    patch = np.linspace(0.2, 0.8, 20 * 20 * 20, dtype=np.float32).reshape(20, 20, 20)
    v_small_pad[30:50, 30:50, 30:50] = patch
    v_large_pad[10:30, 10:30, 10:30] = patch
    f1 = extract_foreground_image_features(v_small_pad)
    f2 = extract_foreground_image_features(v_large_pad)
    assert abs(f1["fg_mean"] - f2["fg_mean"]) < 1e-6
    assert abs(f1["fg_std"] - f2["fg_std"]) < 1e-6

    # 2. Unseen category in eval fold does not crash pipeline
    rows = []
    for f in range(5):
        for i in range(6):
            rows.append({
                "anon_pid": f"P{f*6+i:03d}",
                "patient_id": f"TCGA-{f:02d}-{i:02d}",
                "fold": f,
                "true_label": i % 2,
                "pixel_spacing_x_mm": 0.75 + 0.05 * i,
                "dz_median_mm": 5.0,
                "z_span_mm": 400.0,
                "n_slices": 80.0,
                "eff_iso_mm": 5.0,
                "pad_frac_80cube": 0.6,
                "series_count": 1.0,
                "any_repaired_stack": 0.0,
                "contrast_recorded": 1.0,
                "manufacturer": "UNSEEN_MFR" if (f == 0 and i == 0) else "GE",
                "kernel": "STANDARD",
            })
    df = pd.DataFrame(rows)
    oof = fit_eval_oof(df, None, M1_NUM_COLS, M1_CAT_COLS, is_m0=False)
    assert len(oof) == 30 and oof["predicted_prob"].notna().all()





