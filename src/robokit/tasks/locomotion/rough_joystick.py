"""Rough joystick: a Unitree Go1 or G1 tracks twist commands over stairs, slopes and bumps with a height scan."""

import math
from dataclasses import replace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.env import Build, Component, Env, Observation, Reset, Reward, Termination, Use
from robokit.sim import Sim
from robokit.tasks.locomotion import joystick
from robokit.tasks.locomotion.joystick import G1_SCENE, GO1_SCENE, build_scene


TERRAINS = {
    "flat": 0.2,
    "stairs": 0.2,
    "stairs_inv": 0.2,
    "slope": 0.1,
    "slope_inv": 0.1,
    "random_rough": 0.1,
    "wave": 0.1,
}
"""The terrain's columns and the share of robots spawning on each."""


class Scan(joystick.Feet):
    """`Feet` with foot heights and a height scan from rays cast down: a grid below `body`, a ring below each foot.

    Args:
        sites: The feet's sites.
        body: The body below which a 1.6 x 1.0 m grid of rays at 0.1 m looks down, turned by its yaw.
        torso: The body the upright reward levels to the terrain's normal.
        ring: Each foot's ray ring: its radius (m) and its rays around a center ray.
        normal: Fit the terrain's normal (the upright reward's up) to 32 of the grid's hits, else up.
    """

    def __init__(
        self,
        env: Env,
        command: joystick.Command,
        sites: Sequence[str],
        body: str,
        torso: str,
        ring: Tuple[float, int],
        normal: bool = False,
    ):
        super().__init__(env, command, sites)
        robot, n, device = self.robot, env.num_envs, env.device
        feet, self.fit, self.torso = len(sites), normal, robot.find_bodies([torso])[0]
        # rays down from the scan body (a grid, x fastest), then from each foot (a ring, its center first)
        grid_x, grid_y = torch.linspace(-0.8, 0.8, 17), torch.linspace(-0.5, 0.5, 11)  # m
        grid_xy = torch.meshgrid(grid_x, grid_y, indexing="xy")
        grid = torch.stack([*grid_xy, torch.zeros(len(grid_y), len(grid_x))], -1).reshape(-1, 3)
        angle = 2 * math.pi * torch.arange(ring[1]) / ring[1]
        circle = torch.stack([ring[0] * angle.cos(), ring[0] * angle.sin(), 0 * angle], 1)
        circle = torch.cat([torch.zeros(1, 3), circle])
        self.offsets = torch.cat([grid, circle.repeat(feet, 1)]).to(device)  # in each frame, turned by its yaw
        self.grid, self.body = len(grid), robot.find_bodies([body])[0]
        # each ray's frame (0: the scan body, 1 + f: foot f)
        self.frame = torch.tensor([0] * len(grid) + [1 + f for f in range(feet) for _ in circle], device=device)
        rays = len(self.offsets)
        self.origin = torch.zeros(n, rays, 3, device=device)  # m
        self.dist = torch.zeros(n, rays, device=device)  # m to the first hit, -1 on a miss
        self.hit_normal = torch.zeros(n, rays, 3, device=device)  # each hit surface's normal
        down = torch.tensor([0.0, 0.0, -1.0], device=device).repeat(n, rays, 1)
        self.rays = wp.from_torch(self.origin, dtype=wp.vec3), wp.from_torch(down, dtype=wp.vec3)
        self.hits = wp.from_torch(self.dist), wp.from_torch(self.hit_normal, dtype=wp.vec3)
        self.hits += (wp.zeros((n, rays), dtype=int, device=env.sim.device),)
        self.fit_rays = torch.linspace(0, len(grid) - 1, 32, device=device).long()  # the normal's plane
        self.scan = torch.zeros(n, len(grid), device=device)  # m / 5, within [0, 1]
        self.normal = torch.tensor([0.0, 0.0, 1.0], device=device).repeat(n, 1)
        self.upright = torch.zeros(n, device=device)
        """exp(-|the terrain normal's x and y in the torso's frame|^2 / 0.2), the upright reward to the terrain."""

    def step(self, env: Env):
        super().step(env)
        mat = self.robot.data.body_link_mat_w[:, self.torso]
        tilt = torch.einsum("nji,nj->ni", mat, self.normal)[:, :2]
        self.upright.copy_(torch.exp(-(tilt**2).sum(1) / 0.2))  # in place, as all state: CUDA graphs may replay it

    @torch.compile
    def heights(self, env: Env) -> torch.Tensor:
        """Cast the rays from their frames, turned by each frame's yaw; the scan, the normal and the foot heights."""
        robot, feet, n = self.robot.data, self.sites, env.num_envs
        body = slice(self.body, self.body + 1)
        frame_pos = torch.cat([robot.body_link_pos_w[:, body], robot.site_pos_w[:, feet]], 1)
        frame_mat = torch.cat([robot.body_link_mat_w[:, body], robot.site_mat_w[:, feet]], 1)[:, self.frame]
        yaw = torch.atan2(frame_mat[..., 1, 0], frame_mat[..., 0, 0])
        x, y = self.offsets[:, 0], self.offsets[:, 1]
        offset = torch.stack([yaw.cos() * x - yaw.sin() * y, yaw.sin() * x + yaw.cos() * y, torch.zeros_like(yaw)], -1)
        self.origin.copy_(frame_pos[:, self.frame] + offset)
        cast = torch.compiler.disable(Sim.cast_rays)  # Warp runs eagerly, between the compiled parts
        cast(env.sim, *self.rays, self.hits, groups=[0])  # pyright: ignore[reportCallIssue]  (group 0: the terrain)
        # --- height scan: misses read the scan's 5 m range ---
        scan = self.dist[:, : self.grid]  # m, -1 on a miss
        scan_hit = (scan >= 0) & (scan <= 5.0)
        self.scan.copy_(torch.where(scan_hit, scan, 5.0) / 5.0)
        # --- terrain normal: a plane fit to 32 of the scan's hits, else up ---
        if self.fit:
            fit_hit = scan_hit[:, self.fit_rays]
            points = self.origin[:, self.fit_rays].clone()
            points[..., 2] -= scan[:, self.fit_rays].clamp(min=0.0)  # the rays point straight down
            hits = fit_hit.sum(1)
            mean = (points * fit_hit[..., None]).sum(1) / hits.clamp(min=1)[:, None]
            centered = (points - mean[:, None]) * fit_hit[..., None]
            covariance = torch.einsum("bni,bnj->bij", centered, centered)
            finite = covariance.isfinite().all(-1).all(-1)
            eye = torch.eye(3, device=env.device)
            c = torch.where(finite[:, None, None], covariance, eye)
            # the eigenvalues in closed form (Smith 1961): linalg.eigh checks its errors on the host
            eps = torch.finfo(c.dtype).eps
            mean = c.diagonal(dim1=1, dim2=2).mean(1)
            p = ((c - mean[:, None, None] * eye) ** 2).sum((1, 2)).div(6).sqrt().clamp(min=eps)
            b = (c - mean[:, None, None] * eye) / p[:, None, None]
            angle = ((b[:, 0] * torch.linalg.cross(b[:, 1], b[:, 2])).sum(1) / 2).clamp(-1.0, 1.0).acos() / 3
            turns = [angle + 2 * math.pi / 3, angle + 4 * math.pi / 3, angle]  # the smallest, middle and largest
            eigenvalues = mean[:, None] + 2 * p[:, None] * torch.stack(turns, 1).cos()
            r = c - eigenvalues[:, :1, None] * eye  # the smallest's eigenvector: the largest cross product of 2 rows
            crosses = torch.stack(
                [
                    torch.linalg.cross(r[:, 0], r[:, 1]),
                    torch.linalg.cross(r[:, 0], r[:, 2]),
                    torch.linalg.cross(r[:, 1], r[:, 2]),
                ],
                1,
            )
            normal = crosses.gather(1, crosses.norm(dim=2).argmax(1)[:, None, None].expand(-1, 1, 3))[:, 0]
            normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            normal = torch.where(normal[:, 2:] < 0, -normal, normal)  # pointing up
            planar = eigenvalues[:, 0] / eigenvalues[:, 1].clamp(min=eps) < 0.1
            spread = eigenvalues[:, 1] > eigenvalues[:, 2].clamp(min=eps) * 1e-6
            good = planar & spread & finite & (hits >= 3)
            self.normal.copy_(torch.where(good[:, None], normal, eye[2]))
        # --- foot heights: a missed ray reads 1 m, or the foot's height above z 0 if all of its rays miss ---
        dist = self.dist[:, self.grid :].view(n, len(feet), -1)
        hit = (dist >= 0) & (dist <= 1.0)
        inside = self.hit_normal[:, self.grid :, 2].view(n, len(feet), -1) < 0  # hit a backface
        dist = torch.where(hit & inside, 0.0, dist)
        miss = torch.where(hit.any(-1, keepdim=True), 1.0, robot.site_pos_w[:, feet, 2:].clamp(0.0, 1.0))
        return torch.where(hit, dist, miss).min(-1).values

    def height_scan(self, env: Env) -> torch.Tensor:
        """`scan`, the observation."""
        return self.scan

    def terrain_upright(self, env: Env) -> torch.Tensor:
        """`upright`, the reward."""
        return self.upright


class Terrain(Component):
    """Each reset world's row, up after walking 80% of the commanded way (at most half a tile), down under half."""

    def __init__(self, env: Env, command: joystick.Command):
        n, device, mjm = env.num_envs, env.device, env.sim.mjm
        self.command, self.robot = command, env.sim.entity("robot")
        rows, columns = mjm.numeric("terrain/shape").data.astype(int)  # `joystick.build_scene`'s terrain numerics
        origins = mjm.numeric("terrain/origins").data.reshape(rows, columns, 3)
        self.origins = torch.tensor(origins, device=device, dtype=torch.float32)  # (rows, columns, 3)
        share = mjm.numeric("terrain/shares").data * (n - columns)  # each world's column, by share
        whole = np.floor(share)
        counts = 1 + whole.astype(int)
        counts[np.argsort(whole - share)[: n - counts.sum()]] += 1
        counts = torch.tensor(counts, device=device)
        self.columns = torch.repeat_interleave(torch.arange(columns, device=device), counts)  # each world's
        self.tile, *self.bounds = mjm.numeric("terrain/size").data.tolist()  # m: the tile, the base's x and y
        self.levels = torch.randint(0, 6, (n,), device=device)  # each world's row
        self.hold = torch.ones((), dtype=torch.bool, device=device)  # the levels through the next reset
        self.start = torch.zeros(n, 2, device=device)  # m, the base's x and y
        self.commanded = torch.zeros(n, 2, device=device)  # m, the commanded displacement so far
        self.off = torch.zeros(n, dtype=torch.bool, device=device)  # the base within 0.3 m of the terrain's edge

    @torch.compile
    def place(self, env: Env, mask: torch.Tensor):
        """The reset: the worlds `mask` marks on their rows' tiles, as joystick's resets place them."""
        command, tile, origins = self.command.command, self.tile, self.origins
        walked = (self.robot.data.root_link_pos_w[:, :2] - self.start).norm(dim=1)
        time_left = (20.0 - env.steps * env.dt).clamp(min=0.0)  # s of the episode
        commanded = self.commanded.norm(dim=1) + command[:, :2].norm(dim=1) * time_left  # m, over the episode
        up = (walked > (0.8 * commanded).clamp(max=tile / 2)) & (commanded >= 1.0) & ~self.hold
        down = (walked < 0.5 * commanded) & ~up & ~self.hold
        level = self.levels + up.long() - down.long()
        rows = len(origins)
        level = torch.where(level >= rows, torch.randint_like(level, rows), level.clamp(min=0))  # past the top: any
        self.levels.copy_(torch.where(mask, level, self.levels))
        self.hold.fill_(False)
        origin = origins[self.levels, self.columns]
        t_world_base = mdp.reset_base(env, mask, xy=0.5, z=(0.01, 0.05), yaw=3.14, origin=origin)  # as joystick's
        mdp.reset_joints(env, mask, clamp=True, soft=0.9)
        self.start.copy_(torch.where(mask[:, None], t_world_base[:, :2], self.start))
        self.commanded.copy_(torch.where(mask[:, None], 0.0, self.commanded))

    @torch.compile
    def step(self, env: Env):
        """Add this step's commanded displacement, in the world frame."""
        command, heading = self.command.command, self.robot.data.heading_w
        x = heading.cos() * command[:, 0] - heading.sin() * command[:, 1]
        y = heading.sin() * command[:, 0] + heading.cos() * command[:, 1]
        self.commanded += torch.stack([x, y], 1) * env.dt
        bound_x, bound_y = self.bounds
        base = self.robot.data.root_link_pos_w[:, :2].abs()
        self.off.copy_((base[:, 0] > bound_x - 0.3) | (base[:, 1] > bound_y - 0.3))

    def at_edge(self, env: Env) -> torch.Tensor:
        """`off`: the base within 0.3 m of the terrain's edge."""
        return self.off

    @staticmethod
    def curriculum(env: Env, step: int):
        """The command curriculum; at step 0, rows 0 to 5 again, held through the next reset."""
        joystick.Command.curriculum(env, step)
        if step == 0:
            terrain = env.component(Terrain)
            terrain.levels.copy_(torch.randint_like(terrain.levels, 6))
            terrain.hold.fill_(True)


def observations(flat: Mapping[str, Sequence[Observation]]) -> Dict[str, List[Observation]]:
    """The flat task's observations with the height scan after the command; its noise in m / 5."""
    return {
        "policy": [*flat["policy"], Observation(Scan.height_scan, noise=0.1 / 5.0)],
        "critic": [*flat["critic"][:-1], Observation(Scan.height_scan), flat["critic"][-1]],
    }


GO1 = replace(
    joystick.GO1,
    scene=Build(  # on the terrain: 500 CCD iterations, the self-contacts below the trunk
        build_scene,
        **{**GO1_SCENE, "physics": replace(GO1_SCENE["physics"], ccd_iterations=500)},
        terrains=TERRAINS,
        contacts={
            "shank_collision": r"(FR|FL|RR|RL)_calf_collision[12]",
            "trunk_head_collision": r"(trunk|head)_collision",
            "illegal": r"(FR|FL|RR|RL)_thigh_collision[123]",
        },
        self_collision="trunk",
        njmax=1500,
        nconmax=35,
        maxmatch=500,
    ),
    observations=observations(joystick.GO1.observations),
    components={  # the terrain last: built after the command it reads, it keeps the push's reset draws first
        **joystick.GO1.components,
        "feet": Use(Scan, sites=("FR", "FL", "RR", "RL"), body="trunk", torso="trunk", ring=(0.04, 4), normal=True),
        "terrain": Terrain,
    },
    rewards={
        **joystick.GO1.rewards,
        "upright": Reward(Scan.terrain_upright, weight=1.0),  # to the terrain's normal
        "self_collisions": Reward(mdp.contact_force, weight=-0.1, sensor="robot/self_collision"),
        "shank_collision": Reward(mdp.contact_force, weight=-0.1, sensor="shank_collision"),
        "trunk_head_collision": Reward(mdp.contact_force, weight=-0.1, sensor="trunk_head_collision"),
    },
    terminations={  # also a thigh touching the terrain
        **joystick.GO1.terminations,
        "off_terrain": Termination(Terrain.at_edge, time_out=True),
        "fell": Termination(mdp.contact_force, sensor="illegal"),
    },
    resets={"terrain": Reset(Terrain.place)},  # the robots on their rows' tiles
    curriculum=Terrain.curriculum,
)
"""The Go1 on 4096 worlds, ending an episode when a thigh touches the terrain."""
G1 = replace(
    GO1,
    scene=Build(  # on the terrain: 500 CCD iterations, the self-contacts below the pelvis
        build_scene,
        **{**G1_SCENE, "physics": replace(G1_SCENE["physics"], ccd_iterations=500)},
        terrains=TERRAINS,
        self_collision="pelvis",
        njmax=1500,
        nconmax=70,
        maxmatch=500,
    ),
    observations=observations(joystick.G1.observations),
    components={
        **joystick.G1.components,
        "feet": Use(Scan, sites=("left_foot", "right_foot"), body="pelvis", torso="torso_link", ring=(0.03, 6)),
        "terrain": Terrain,
    },
    rewards=joystick.G1.rewards,
    terminations={**joystick.G1.terminations, "off_terrain": Termination(Terrain.at_edge, time_out=True)},
)
"""The G1 on 4096 worlds, ending an episode when it tilts past 70 degrees."""


__all__ = ["G1", "GO1", "TERRAINS", "observations"]
