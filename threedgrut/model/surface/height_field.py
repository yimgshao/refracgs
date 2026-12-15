from typing import Tuple
import torch
from torch import nn
import torch.nn.functional as F

import numpy as np
from omegaconf import DictConfig
import time

import open3d as o3d

from threedgrut.datasets.protocols import Batch
from threedgrut.model.surface.base import BasicSurface, SurfaceHit
from .utils import generate_mesh, get_embedder
from .utils import fast_intersect_and_normal, hit_extract, mesh_subdivide, sub_trace
from .utils import compute_vertex_normals, phong_intersect_normal
from water_tracer import WTracer


class HeightFieldSurface(BasicSurface):
    """ Height field water surface """   
    def __init__(self, conf: DictConfig, device='cuda'):
        super().__init__(conf, device=device)
        self.recursive_iter = conf.surface.recursive_iter
        self.render_mode = False
        self._hf_net = HFNetwork(conf).to(device)
        self.wtracer = WTracer(conf)
        self.surface_path = None
        self.dynamic = self._hf_net.dynamic

        if self.surface_path is not None:
            self.vertices, self.triangles = self.load_geometry(self.surface_path)
            self.wtracer.build_bvh(self.vertices, self.triangles)
        else:
            self.vertices, self.triangles = generate_mesh(conf.surface.bounds, conf.surface.step)
            self.vertices, self.triangles = self.vertices.to(self.device), self.triangles.to(self.device)


    def forward(self, batch: Batch, iter: int) -> SurfaceHit:
        """
        Calculate the refraction effect of light on the water surface and deflect the light.

        Batch:  
            rays_ori: torch.Tensor  # [B, H, W, 3]
            rays_dir: torch.Tensor  # [B, H, W, 3]
            T_to_world: torch.Tensor  # [B, 4, 4]
            intrinsics: list  # [fx, fy, cx, cy]
        """
        rays_ori, rays_dir = batch.rays_ori, batch.rays_dir

        capture_time = None
        if self.dynamic:
            assert torch.all(batch.time is not None and batch.time == batch.time[0]), (
                "All images in a dynamic surface batch must share the same capture time"
            )
            capture_time = batch.time[0]

        hit_i, hit_t, hit_mask, vertices, triangles = self.recursive_tracing(
            rays_ori, rays_dir, self.recursive_iter, time=capture_time
        )

        # save hit points
        if False:
            hit_points = rays_ori + hit_t.unsqueeze(-1) * rays_dir
            np.save(f"intersect/{time.time()}.npy", hit_points.reshape(-1, 3).cpu().numpy())

        # warmup iter
        if not self.render_mode and iter < 1000:
            vertices[..., 2] = vertices[..., 2].detach()

        if not self.render_mode and iter < 7500:
            hit_vertices = vertices[triangles[hit_i]]  # (..., 3, 3)
            hit_position, hit_normal = fast_intersect_and_normal(rays_ori, rays_dir, hit_vertices)
        else:
            if self.render_mode and not self.dynamic:
                vertex_normals = self.normals
            else:
                vertex_normals = compute_vertex_normals(vertices, triangles)

            hit_position, hit_normal = phong_intersect_normal(rays_ori, rays_dir, vertices, triangles, vertex_normals, hit_i)

        return SurfaceHit(
            hit_mask=hit_mask.unsqueeze(-1),
            position=hit_position,
            normal=hit_normal
        )

    def recursive_tracing(
        self, rays_ori: torch.Tensor, rays_dir: torch.Tensor, iter=3, time=None
    ):
        if not self.dynamic and (self.render_mode or self.surface_path is not None):
            vertices, triangles = self.vertices, self.triangles
            hit_i, hit_t = self.wtracer.trace(rays_ori, rays_dir)
            return hit_i, hit_t, hit_t > 0.0, vertices, triangles

        needs_grad = torch.is_grad_enabled() and not self.render_mode
        vertices = self.query_network(
            self.vertices, requires_grad=needs_grad and iter == 0, time=time
        )
        triangles = self.triangles
        self.wtracer.build_bvh(vertices, triangles)
        hit_i, hit_t = self.wtracer.trace(rays_ori, rays_dir)
        hit_mask = hit_t > 0.0

        for i in range(iter):
            # extract mesh
            vertices, triangles, hit_i, hit_t = hit_extract(
                vertices, triangles, hit_i, hit_t
            )

            # subdivide
            vertices, triangles = mesh_subdivide(vertices, triangles)
            triangles = triangles.int()

            # query network for more accurate z
            vertices = self.query_network(
                vertices, requires_grad=needs_grad and i == iter - 1, time=time
            )

            # sub trace
            sub_hit_i, sub_hit_t = sub_trace(
                vertices, triangles, rays_ori, rays_dir, hit_i, hit_t
            )
            triangles = triangles.view(-1, 3)
            hit_i = hit_i * 4 + sub_hit_i
            hit_t = sub_hit_t

        return hit_i, hit_t, hit_mask, vertices, triangles

    def query_network(self, vertices, requires_grad=True, time=None):
        xy = vertices[..., :2]
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            z = self._hf_net(xy, time=time)
        return torch.cat([xy, z], dim=-1)

    def batch_query_network(self, vertices, requires_grad=True, batch_size=1024 * 8, time=None):
        results = []
        for start in range(0, vertices.shape[0], batch_size):
            batch = vertices[start : start + batch_size]
            results.append(
                self.query_network(batch, requires_grad=requires_grad, time=time)
            )
        return torch.cat(results, dim=0)

    def subdivide_mesh(self, vertices: torch.Tensor, triangles: torch.Tensor, subdivide_num=3) -> Tuple[torch.Tensor, torch.Tensor]:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices.cpu().numpy())
        mesh.triangles = o3d.utility.Vector3iVector(triangles.cpu().numpy())

        mesh = mesh.subdivide_midpoint(number_of_iterations=subdivide_num)
        new_vertices = torch.from_numpy(np.asarray(mesh.vertices)).to(vertices.device).to(torch.float32)
        new_triangles = torch.from_numpy(np.asarray(mesh.triangles)).to(triangles.device).to(torch.int32)

        return new_vertices, new_triangles
    
    @torch.no_grad()
    def make_trained_mesh(self) -> Tuple[torch.Tensor, torch.Tensor]:
        step = self.conf.surface.step / 2**self.recursive_iter
        vertices, triangles = generate_mesh(self.conf.surface.bounds, step)
        vertices = self.query_network(vertices.to(self.device), requires_grad=False)
        return vertices, triangles.to(self.device)

    @torch.no_grad()
    def set_render_mesh(self, vertices: torch.Tensor, triangles: torch.Tensor) -> None:
        vertices = vertices.contiguous()
        triangles = triangles.contiguous()
        normals = compute_vertex_normals(vertices, triangles)
        self.wtracer.build_bvh(vertices, triangles)

        self.vertices = vertices
        self.triangles = triangles
        self.normals = normals

    def switch_to_render_mode(self):
        if self.render_mode:
            return

        if self.dynamic:
            self.render_mode = True
            return

        if self.surface_path is None:
            vertices, triangles = self.make_trained_mesh()
        else:
            vertices, triangles = self.load_geometry(self.surface_path)

        self.set_render_mesh(vertices, triangles)
        self.render_mode = True

    @torch.no_grad()
    def save_geometry(self, path, time=None):
        if self.dynamic:
            if time is None:
                raise ValueError("Dynamic surface export requires a snapshot time")
            step = self.conf.surface.step / 2**self.recursive_iter
            vertices, triangles = generate_mesh(self.conf.surface.bounds, step)
            vertices = self.batch_query_network(
                vertices.to(self.device), requires_grad=False, time=time
            )
        else:
            vertices = self.query_network(self.vertices, requires_grad=False)
            triangles = self.triangles

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices.detach().cpu().numpy())
        mesh.triangles = o3d.utility.Vector3iVector(triangles.detach().cpu().numpy())
        if not o3d.io.write_triangle_mesh(str(path), mesh):
            raise OSError(f"Failed to write water surface mesh: {path}")

    def load_geometry(self, path):
        mesh = o3d.io.read_triangle_mesh(path)
        vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=self.device)
        triangles = torch.tensor(np.asarray(mesh.triangles), dtype=torch.int32, device=self.device)
        return vertices, triangles
    

# MLP + Positional Encoding
class HFNetwork(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.init_depth = conf.surface.init_depth
        self.dynamic = conf.surface.get("dynamic", False)
        self.time_embed_fn = None

        input_dims = 2
        output_dims = 1
        multires = conf.surface.network.multires
        internal_dims = conf.surface.network.internal_dims
        hidden = conf.surface.network.hidden
        final_dim_init = conf.surface.network.final_dim_init
        self.embed_fn = None

        if multires > 0:
            embed_fn, input_ch = get_embedder(multires, input_dims)
            self.embed_fn = embed_fn
            input_dims = input_ch

        if self.dynamic:
            time_multires = conf.surface.network.get("time_multires", 0)
            time_input_ch = 1
            if time_multires > 0:
                self.time_embed_fn, time_input_ch = get_embedder(time_multires, input_dims=1)
            input_dims += time_input_ch

        net = (torch.nn.Linear(input_dims, internal_dims, bias=False), torch.nn.LeakyReLU())
        for i in range(hidden-1):
            net = net + (torch.nn.Linear(internal_dims, internal_dims, bias=False), torch.nn.LeakyReLU())
            
        net = net + (torch.nn.Linear(internal_dims, output_dims, bias=False),)
        net[-1].apply(lambda m: nn.init.uniform_(m.weight, a=-final_dim_init, b=final_dim_init))
        self.net = torch.nn.Sequential(*net)

    def forward(self, p, *, time=None):
        if self.embed_fn is not None:
            p = self.embed_fn(p)
        if self.dynamic:
            if time is None:
                raise ValueError("Dynamic height field requires capture time")
            time_feature = time.to(device=p.device, dtype=p.dtype).reshape(1)
            if self.time_embed_fn is not None:
                time_feature = self.time_embed_fn(time_feature)
            time_feature = time_feature.expand(*p.shape[:-1], time_feature.shape[-1])
            p = torch.cat((p, time_feature), dim=-1)
        return self.net(p) + self.init_depth

  