"""Time-invariant model data for Newton Level-3 BST-MPM.

数学角色：保存粒子数、网格尺寸、dx、材料参数 E/nu/rho、Lamé 参数 lambda/mu、重力、边界宽度等常量。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import warp as wp

# Material ids stored per particle. Only Neo-Hookean and linear elastic are active now.
MATERIAL_COROTATIONAL = 0
MATERIAL_NEO_HOOKEAN = 1
MATERIAL_LINEAR_ELASTIC = 2

# Collider ids consumed by contact kernels. Current implemented collider: finite cylinder.
COLLIDER_NONE = 0
COLLIDER_CYLINDER = 1
COLLIDER_CAPSULE = 2
COLLIDER_BOX = 3


@dataclass
class BSTMPMModel:
    """Time-invariant BST-MPM model data.

    This is intentionally Newton-style: immutable-ish model data lives here,
    time-varying particle/grid data lives in BSTMPMState, and stepping is
    owned by SolverBSTMPM.
    """

    # Number of material particles representing biological soft tissue.
    particle_count: int
    # Background grid resolution (nx, ny, nz). Grid is temporary and reset every step.
    grid_size: Tuple[int, int, int]
    grid_min: Tuple[float, float, float]
    dx: float
    inv_dx: float

    # E, nu, rho are converted to Lamé parameters lambda/mu for stress computation.
    young_modulus: float
    poisson_ratio: float
    lam: float
    mu: float
    density: float
    gravity: Tuple[float, float, float]

    boundary_width: int
    grid_damping: float
    default_material_type: int
    device: str

    @staticmethod
    def create(
        # Number of material particles representing biological soft tissue.
    particle_count: int,
        # Background grid resolution (nx, ny, nz). Grid is temporary and reset every step.
    grid_size: Tuple[int, int, int],
        grid_min: Tuple[float, float, float],
        dx: float,
        # E, nu, rho are converted to Lamé parameters lambda/mu for stress computation.
    young_modulus: float,
        poisson_ratio: float,
        density: float,
        device: str,
        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
        boundary_width: int = 2,
        grid_damping: float = 1.0,
        material_type: int = MATERIAL_NEO_HOOKEAN,
    ) -> "BSTMPMModel":
        if dx <= 0.0:
            raise ValueError("dx must be positive.")
        if particle_count <= 0:
            raise ValueError("particle_count must be positive.")
        if not (-1.0 < poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must be in (-1, 0.5).")

        # inv_dx is used frequently in kernels for coordinate conversion and stress scaling.
        inv_dx = 1.0 / dx
        # Lamé shear parameter: mu = E / [2(1+nu)].
        mu = young_modulus / (2.0 * (1.0 + poisson_ratio))
        # Lamé volumetric parameter: lambda = E nu / [(1+nu)(1-2nu)].
        lam = young_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))

        return BSTMPMModel(
            particle_count=particle_count,
            grid_size=grid_size,
            grid_min=grid_min,
            dx=dx,
            inv_dx=inv_dx,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            lam=lam,
            mu=mu,
            density=density,
            gravity=gravity,
            boundary_width=boundary_width,
            grid_damping=grid_damping,
            default_material_type=material_type,
            device=device,
        )

    def state(self, particle_x_np, particle_spacing: float, particle_v_np=None):
        from .mpm_state import BSTMPMState

        return BSTMPMState.create(
            model=self,
            particle_x_np=particle_x_np,
            particle_spacing=particle_spacing,
            particle_v_np=particle_v_np,
        )

    @property
    def grid_count(self) -> int:
        nx, ny, nz = self.grid_size
        return int(nx) * int(ny) * int(nz)

    @property
    def gravity_vec3(self) -> wp.vec3:
        return wp.vec3(self.gravity[0], self.gravity[1], self.gravity[2])

    @property
    def grid_min_vec3(self) -> wp.vec3:
        return wp.vec3(self.grid_min[0], self.grid_min[1], self.grid_min[2])

    @property
    def particle_radius(self):
        # Newton viewer accepts scalar radii or array-like radii depending on version.
        # Keep this scalar for simple adapters; callers can allocate an array if needed.
        return self.dx * 0.75


# Backward-compatible alias for early prototypes.
BSTMpmModel = BSTMPMModel
