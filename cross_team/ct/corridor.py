# Corridor with one narrow door, built from VMAS primitives (same style as vmas/scenarios/give_way.py).
# kind 'P': door with a side pocket in its middle (one agent can step aside). kind 'R': plain door (one agent must back out).
# Agents travel east (dir +1) or west (dir -1). Bodies: 'holo' (velocity-controlled holonomic) or 'diff' (differential drive).
import torch
from vmas.simulator.core import Agent, Landmark, Line, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.controllers.velocity_controller import VelocityController
from vmas.simulator.dynamics.diff_drive import DiffDrive

L, HW, D, DW, R = 2.5, 0.4, 0.6, 0.14, 0.1      # half length, corridor half width, door half length, door half width, agent radius
PK_HALF, PK_DEPTH = 0.15, 0.32                   # pocket half width (x) and depth (y above door wall)
POCKET = (0.0, DW + PK_DEPTH / 2)               # pocket centre
VMAX = 0.5

def walls(kind):
    """List of (x0, y0, x1, y1) wall segments."""
    w = [(-L, -HW, -L, HW), (L, -HW, L, HW)]
    for sx in (-1, 1):
        w += [(sx * L, HW, sx * D, HW), (sx * L, -HW, sx * D, -HW), (sx * D, DW, sx * D, HW), (sx * D, -DW, sx * D, -HW)]
    w += [(-D, -DW, D, -DW)]
    if kind == 'P':
        w += [(-D, DW, -PK_HALF, DW), (PK_HALF, DW, D, DW), (-PK_HALF, DW, -PK_HALF, DW + PK_DEPTH),
              (PK_HALF, DW, PK_HALF, DW + PK_DEPTH), (-PK_HALF, DW + PK_DEPTH, PK_HALF, DW + PK_DEPTH)]
    else:
        w += [(-D, DW, D, DW)]
    return w

class Corridor(BaseScenario):
    def make_world(self, batch_dim, device, **kw):
        self.kind = kw.pop('kind', 'P'); self.bodies = kw.pop('bodies', ['holo', 'holo']); self.dirs = kw.pop('dirs', [1, -1])
        self.gen = kw.pop('gen', None)
        world = World(batch_dim, device, drag=0, dt=0.05, linear_friction=0.1, substeps=5, collision_force=500)
        for i, b in enumerate(self.bodies):
            if b == 'holo':
                a = Agent(name=f'a{i}', shape=Sphere(R), rotatable=False, u_range=VMAX, f_range=1.1, v_range=VMAX, linear_friction=0.1)
                a.controller = VelocityController(a, world, [2, 6, 0.002], 'standard')
            else:
                a = Agent(name=f'a{i}', shape=Sphere(R), collide=True, u_range=[VMAX, 2.0], u_multiplier=[1, 1], dynamics=DiffDrive(world, integration='rk4'))
            a.body = b; world.add_agent(a)
        self.segs = walls(self.kind)
        for j, (x0, y0, x1, y1) in enumerate(self.segs):
            lm = Landmark(name=f'w{j}', collide=True, shape=Line(length=float(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)))
            world.add_landmark(lm)
        return world

    def reset_world_at(self, env_index=None):
        import math
        dev = self.world.device; B = self.world.batch_dim
        for j, (x0, y0, x1, y1) in enumerate(self.segs):
            lm = self.world.landmarks[j]
            lm.set_pos(torch.tensor([(x0 + x1) / 2, (y0 + y1) / 2], device=dev), batch_index=env_index)
            lm.set_rot(torch.tensor([math.atan2(y1 - y0, x1 - x0)], device=dev), batch_index=env_index)
        n = B if env_index is None else 1
        g = self.gen
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g)
        front = {1: u(1.3, 2.1), -1: u(1.3, 2.1)}; seen = {1: 0, -1: 0}
        for a, d in zip(self.world.agents, self.dirs):
            s0 = torch.clamp(-front[d] - 0.45 * seen[d], min=-(L - R - 0.05)); seen[d] += 1  # inside the corridor (fix 2026-12-21: the third agent could spawn behind the back wall)
            pos = torch.stack([d * s0, (torch.rand(n, generator=g) - 0.5) * 0.06], 1).to(dev)
            a.set_pos(pos if env_index is None else pos[0], batch_index=env_index)
            if a.body == 'diff':
                rot = torch.full((n, 1), 0.0 if d == 1 else math.pi, device=dev)
                a.set_rot(rot if env_index is None else rot[0], batch_index=env_index)
            else:
                a.controller.reset(env_index)

    def observation(self, agent):
        return torch.cat([agent.state.pos, agent.state.vel], -1)

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim, device=self.world.device)

def _process_action(self, agent):
    if agent.body == 'holo':
        from vmas.simulator.utils import TorchUtils
        agent.action.u = TorchUtils.clamp_with_norm(agent.action.u, VMAX)
        small = torch.linalg.vector_norm(agent.action.u, dim=1) < 1e-3
        agent.controller.reset(small)
        agent.controller.process_force()
Corridor.process_action = _process_action
