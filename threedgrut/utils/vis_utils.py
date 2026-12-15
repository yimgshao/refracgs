from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

def compute_error_map(pred: torch.Tensor, gt: torch.Tensor, mode='l1', normalize=True, colormap='hot') -> torch.Tensor:
    assert pred.shape == gt.shape, "pred_image and gt_image mush have the same shape"

    if mode == 'l2':
        error = (pred - gt) ** 2
    elif mode == 'l1':
        error = torch.abs(pred - gt)
    else:
        raise ValueError(f"mode must be l1 or l2: {mode}")

    error_gray = error.mean(dim=-1)  # [B, H, W]

    if normalize:
        B = error_gray.shape[0]
        for b in range(B):
            min_val = error_gray[b].min()
            max_val = error_gray[b].max()
            error_gray[b] = (error_gray[b] - min_val) / (max_val - min_val + 1e-8)

    # apply colormap
    cmap = matplotlib.colormaps[colormap]
    error_map = []
    for b in range(error_gray.shape[0]):
        color_mapped = cmap(error_gray[b].cpu().numpy())[..., :3]
        error_map.append(torch.tensor(color_mapped, dtype=torch.float32))

    error_map = torch.stack(error_map, dim=0)  # [B, H, W, 3]

    return error_map


def point_light_position(
    position_ratios: tuple[float, float, float],
    *,
    bounds: Sequence[float] | None = None,
    surface_height: float = 0.0,
) -> tuple[float, float, float]:
    """Place a light at the given fractions of its XYZ intervals.

    Surface bounds provide the X and Y intervals, with Z ranging one unit
    above and below the initial surface height. Without bounds, all three
    intervals are [-1, 1] in world coordinates.
    """
    x_ratio, y_ratio, z_ratio = position_ratios
    if bounds is None:
        bounds = (-1.0, 1.0, -1.0, 1.0)
        surface_height = 0.0

    x_min, x_max, y_min, y_max = bounds
    return (
        x_min + x_ratio * (x_max - x_min),
        y_min + y_ratio * (y_max - y_min),
        surface_height - 1.0 + z_ratio * 2.0,
    )


def blinn_phong_shading(
    normal: torch.Tensor,
    position: torch.Tensor,
    light_position: torch.Tensor,
    view_direction: torch.Tensor,
) -> torch.Tensor:
    """Shade white surfaces under a point light with Blinn-Phong lighting.

    All vectors use world coordinates and have three components on the last
    axis. The light position broadcasts over the surface positions, and
    view_direction points from each surface position toward the viewer.
    """
    normal = F.normalize(normal, dim=-1)
    light_dir = F.normalize(light_position - position, dim=-1)
    view_dir = F.normalize(view_direction, dim=-1)
    halfway_dir = F.normalize(light_dir + view_dir, dim=-1)

    diffuse = (normal * light_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
    specular = (normal * halfway_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0).pow(32)
    specular = torch.where(diffuse > 0.0, specular, 0.0)
    intensity = (0.3 + 0.65 * diffuse + 0.05 * specular).clamp(0.0, 1.0)
    return intensity.expand_as(normal)


def normal_shading(normal: torch.Tensor) -> torch.Tensor:
    """Map world-space normal components on the last axis to RGB in [0, 1]."""
    normal = F.normalize(normal, dim=-1)
    return (0.5 * (normal + 1.0)).clamp(0.0, 1.0)
