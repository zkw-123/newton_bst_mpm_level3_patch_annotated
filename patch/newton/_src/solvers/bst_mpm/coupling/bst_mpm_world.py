"""Minimal rigid + BST-MPM world wrapper.

数学角色：用 operator splitting 顺序推进 Newton rigid solver 和 BST-MPM solver。当前不是 two-way force coupling。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NewtonBSTMPMWorld:
    """Minimal co-simulation container.

    This deliberately moves MPM ownership out of ROS bridge code. A caller can
    keep robot solver/state here and call step() from a bridge, example, or test.
    """

    rigid_model: object
    rigid_solver: object
    rigid_state_0: object
    rigid_state_1: object
    control: object
    contacts: object
    mpm_model: object
    mpm_state: object
    mpm_solver: object
    frame_dt: float
    sim_substeps: int

    # Sequential operator splitting: rigid solver step first, then BST-MPM step.
    def step(self):
        # Substep size shared by rigid and MPM solvers.
        sim_dt = self.frame_dt / float(self.sim_substeps)
        for _ in range(self.sim_substeps):
            if hasattr(self.rigid_state_0, "clear_forces"):
                self.rigid_state_0.clear_forces()
            if hasattr(self.rigid_model, "collide"):
                self.rigid_model.collide(self.rigid_state_0, self.contacts)
            # Newton rigid/articulation dynamics update.
            self.rigid_solver.step(self.rigid_state_0, self.rigid_state_1, self.control, self.contacts, sim_dt)
            self.rigid_state_0, self.rigid_state_1 = self.rigid_state_1, self.rigid_state_0
            # BST-MPM tissue update. Current version does not feed impulses back to rigid bodies.
            self.mpm_solver.step(self.mpm_state, self.mpm_state, control=None, contacts=None, dt=sim_dt)
