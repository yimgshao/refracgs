import torch
from torch import nn

from dataclasses import dataclass
from omegaconf import DictConfig

from threedgrut.datasets.protocols import Batch

@dataclass
class SurfaceHit:
    """ Ray-surface intersection results """
    hit_mask: torch.Tensor   # Whether the ray hits the surface, [B, H, W, 1]
    position: torch.Tensor   # Intersection point, [B, H, W, 3]
    normal: torch.Tensor     # Surface normal in intersection point, [B, H, W, 3]

class BasicSurface(nn.Module):
    """ Basic class for water surface """
    
    def __init__(self, conf: DictConfig, device='cuda'):
        super().__init__()
        self.conf = conf
        self.device = device

    def forward(self, batch: Batch, iter: int) -> SurfaceHit:
        """
        Calculate the refraction effect of light on the water surface and deflect the light.
        In basic water surface, no refraction effect on the rays.

        Batch:  
            rays_ori: torch.Tensor  # [B, H, W, 3]
            rays_dir: torch.Tensor  # [B, H, W, 3]
            T_to_world: torch.Tensor  # [B, 4, 4]
            intrinsics: list  # [fx, fy, cx, cy]
        """
        rays_ori = batch.rays_ori

        hit_mask = torch.zeros_like(
            rays_ori[..., :1],
            dtype=torch.bool,
        )

        normal = torch.zeros_like(rays_ori)
        normal[..., 2] = 1.0

        return SurfaceHit(
            hit_mask=hit_mask,
            position=rays_ori,
            normal=normal,
        )
    
    def switch_to_render_mode(self):
        pass
    
    def save_geometry(self, path: str):
        pass
    