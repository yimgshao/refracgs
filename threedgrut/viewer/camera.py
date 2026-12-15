from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
import viser.transforms as vtf

from threedgrut.datasets.protocols import Batch
from threedgrut.viewer.server import RenderRequest


def make_viewer_batch(
    request: RenderRequest,
    device: torch.device | str,
    *,
    capture_time: float = 0.0
) -> Batch:
    """
    Generate rays from viser camera
    """
    camera = request.camera
    width = request.width
    height = request.height

    fy = height / (
        2.0 * math.tan(camera.fov_y / 2.0)
    )

    fx = fy
    cx = width / 2.0
    cy = height / 2.0

    v, u = torch.meshgrid(
        torch.arange(
            height,
            device=device,
            dtype=torch.float32,
        ),
        torch.arange(
            width,
            device=device,
            dtype=torch.float32,
        ),
        indexing="ij",
    )

    rays_dir = torch.stack(
        [
            (u + 0.5 - cx) / fx,
            (v + 0.5 - cy) / fy,
            torch.ones_like(u),
        ],
        dim=-1,
    )

    rays_dir = F.normalize(
        rays_dir,
        dim=-1,
    ).unsqueeze(0)

    rays_ori = torch.zeros(
        (1, height, width, 3),
        dtype=torch.float32,
        device=device,
    )

    rotation = vtf.SO3(
        np.asarray(
            camera.wxyz,
            dtype=np.float64,
        )
    ).as_matrix()

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rotation.astype(np.float32)
    c2w[:3, 3] = np.asarray(
        camera.position,
        dtype=np.float32,
    )

    T_to_world = (
        torch.from_numpy(c2w)
        .to(
            device=device,
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .contiguous()
    )

    return Batch(
        rays_ori=rays_ori,
        rays_dir=rays_dir,
        T_to_world=T_to_world,
        intrinsics=[fx, fy, cx, cy],
        time=torch.tensor([capture_time], device=device, dtype=torch.float32)
    )