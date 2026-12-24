"""
src/data/crop_geometry.py

Exact physical coordinate mapping for Cancer-Mamba's 80x80x80 Mode-A center crop
and P1 body-bounding-box aspect-preserving candidate representation.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def compute_crop_box_on_original(
    orig_size_xyz: Tuple[int, int, int],
    orig_spacing_xyz: Tuple[float, float, float],
    target_spacing_xyz: Tuple[float, float, float] = (1.5, 1.5, 3.0),
    target_shape_zyx: Tuple[int, int, int] = (80, 80, 80),
) -> Dict[str, Any]:
    """
    Maps the target_shape_zyx center crop in target_spacing_xyz back onto the
    original scan's voxel indices (Z, Y, X) and physical FOV (mm).
    """
    resampled_xyz = [
        max(1, int(round(orig_size_xyz[i] * orig_spacing_xyz[i] / target_spacing_xyz[i])))
        for i in range(3)
    ]
    # Convert to (Z, Y, X)
    r_zyx = (resampled_xyz[2], resampled_xyz[1], resampled_xyz[0])
    o_zyx = (orig_size_xyz[2], orig_size_xyz[1], orig_size_xyz[0])
    os_zyx = (orig_spacing_xyz[2], orig_spacing_xyz[1], orig_spacing_xyz[0])
    ts_zyx = (target_spacing_xyz[2], target_spacing_xyz[1], target_spacing_xyz[0])

    orig_slices = []
    phys_crop_mm = []
    phys_orig_mm = []
    for i in range(3):
        in_len = r_zyx[i]
        out_len = target_shape_zyx[i]
        src_start = max(0, (in_len - out_len) // 2)
        src_end = min(in_len, src_start + out_len)
        # Map resampled index range [src_start, src_end) back to original voxel indices
        scale = ts_zyx[i] / os_zyx[i]
        orig_start = max(0.0, src_start * scale)
        orig_end = min(float(o_zyx[i]), src_end * scale)
        orig_slices.append((orig_start, orig_end))
        phys_crop_mm.append(out_len * ts_zyx[i])
        phys_orig_mm.append(o_zyx[i] * os_zyx[i])

    scan_cov_xyz = [
        min(1.0, phys_crop_mm[2] / max(1e-6, phys_orig_mm[2])),
        min(1.0, phys_crop_mm[1] / max(1e-6, phys_orig_mm[1])),
        min(1.0, phys_crop_mm[0] / max(1e-6, phys_orig_mm[0])),
    ]
    return {
        "resampled_shape_zyx": r_zyx,
        "orig_crop_bounds_zyx": orig_slices,  # [(z0, z1), (y0, y1), (x0, x1)]
        "crop_fov_mm_xyz": [phys_crop_mm[2], phys_crop_mm[1], phys_crop_mm[0]],
        "orig_fov_mm_xyz": [phys_orig_mm[2], phys_orig_mm[1], phys_orig_mm[0]],
        "scan_volume_coverage_frac": float(scan_cov_xyz[0] * scan_cov_xyz[1] * scan_cov_xyz[2]),
    }


def compute_body_foreground_coverage(
    arr_hu_zyx: np.ndarray,
    orig_crop_bounds_zyx: list,
    air_threshold: float = -500.0,
) -> Dict[str, float]:
    """
    Measures fraction of body-foreground voxels (HU > air_threshold) in the original
    volume that fall inside the 120x120x240 mm crop box.
    """
    body_mask = arr_hu_zyx > air_threshold
    total_body = int(np.sum(body_mask))
    if total_body == 0:
        return {"total_body_voxels": 0, "retained_body_voxels": 0, "body_foreground_coverage_frac": 0.0}

    (z0, z1), (y0, y1), (x0, x1) = orig_crop_bounds_zyx
    zi0, zi1 = max(0, int(round(z0))), min(arr_hu_zyx.shape[0], int(round(z1)))
    yi0, yi1 = max(0, int(round(y0))), min(arr_hu_zyx.shape[1], int(round(y1)))
    xi0, xi1 = max(0, int(round(x0))), min(arr_hu_zyx.shape[2], int(round(x1)))

    retained_body = int(np.sum(body_mask[zi0:zi1, yi0:yi1, xi0:xi1]))
    return {
        "total_body_voxels": total_body,
        "retained_body_voxels": retained_body,
        "body_foreground_coverage_frac": float(retained_body / total_body),
    }


def compute_p1_body_box_spec(
    arr_hu_zyx: np.ndarray,
    orig_spacing_xyz: Tuple[float, float, float],
    target_shape: int = 80,
    air_threshold: float = -500.0,
) -> Dict[str, Any]:
    """
    Computes P1 candidate representation geometry: isotropic aspect-preserving
    scaling of the body bounding box to fit inside 80^3 with padding.
    """
    body_mask = arr_hu_zyx > air_threshold
    if not np.any(body_mask):
        z0, z1, y0, y1, x0, x1 = 0, arr_hu_zyx.shape[0], 0, arr_hu_zyx.shape[1], 0, arr_hu_zyx.shape[2]
    else:
        zs = np.where(body_mask.any(axis=(1, 2)))[0]
        ys = np.where(body_mask.any(axis=(0, 2)))[0]
        xs = np.where(body_mask.any(axis=(0, 1)))[0]
        z0, z1 = int(zs[0]), int(zs[-1]) + 1
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1

    bbox_mm_xyz = [
        (x1 - x0) * orig_spacing_xyz[0],
        (y1 - y0) * orig_spacing_xyz[1],
        (z1 - z0) * orig_spacing_xyz[2],
    ]
    max_extent_mm = max(bbox_mm_xyz)
    eff_iso_spacing_mm = max_extent_mm / float(target_shape)
    return {
        "body_bbox_mm_xyz": [round(v, 2) for v in bbox_mm_xyz],
        "p1_effective_iso_spacing_mm": round(float(eff_iso_spacing_mm), 3),
        "p1_inplane_downsampling_ratio": round(float(eff_iso_spacing_mm / orig_spacing_xyz[0]), 2),
    }

