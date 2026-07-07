"""Builder helpers for constructing a standalone tissue block.

数学角色：生成规则粒子块，创建 model/state/solver，并初始化静态圆柱 collider 与 bottom fixed particles。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .collider_data import BSTColliderData
from .mpm_model import BSTMPMModel
from .mpm_state import BSTMPMState
from .solver_bst_mpm import BSTMPMConfig, SolverBSTMPM


# Build particles on a regular Cartesian lattice inside [origin, origin+size).
def build_particle_block(origin: Tuple[float, float, float], size: Tuple[float, float, float], spacing: float) -> np.ndarray:
    """Build a regular particle block using inclusive lower, exclusive upper coordinates."""
    if spacing <= 0.0:
        raise ValueError("spacing must be positive.")

    origin_np = np.asarray(origin, dtype=np.float32)
    size_np = np.asarray(size, dtype=np.float32)
    # Number of particles along each axis; at least one particle per axis.
    counts = np.maximum(np.floor(size_np / float(spacing)).astype(int), 1)

    xs = origin_np[0] + np.arange(counts[0], dtype=np.float32) * spacing
    ys = origin_np[1] + np.arange(counts[1], dtype=np.float32) * spacing
    zs = origin_np[2] + np.arange(counts[2], dtype=np.float32) * spacing
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3).astype(np.float32)


# A compact, reproducible description of the soft-tissue block and solver grid.
@dataclass
class TissueBlockSpec:
    origin: Tuple[float, float, float] = (1.0, 1.0, 0.0)
    size: Tuple[float, float, float] = (0.032, 0.032, 0.022)
    spacing: float = 0.002
    grid_min: Tuple[float, float, float] = (0.96, 0.96, -0.02)
    grid_size: Tuple[int, int, int] = (96, 96, 96)
    dx: float = 0.002
    young_modulus: float = 1.0e5
    poisson_ratio: float = 0.45
    density: float = 1000.0
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    static_cylinder_pos: Tuple[float, float, float] = (1.12, 1.12, 0.04)
    static_cylinder_radius: float = 0.006
    static_cylinder_half_length: float = 0.04


# Convenience factory used by the Level-3 example and future tests.
def create_tissue_block_solver(
    spec: TissueBlockSpec,
    device: str,
    config: BSTMPMConfig | None = None,
    enable_static_cylinder: bool = True,
):
    """Create model, state, solver, and particle source array for a tissue block."""
    # Lagrangian particles carrying tissue state.
    particle_x_np = build_particle_block(spec.origin, spec.size, spec.spacing)
    # Time-invariant constants: grid geometry, material parameters, gravity, etc.
    model = BSTMPMModel.create(
        particle_count=particle_x_np.shape[0],
        grid_size=spec.grid_size,
        grid_min=spec.grid_min,
        dx=spec.dx,
        young_modulus=spec.young_modulus,
        poisson_ratio=spec.poisson_ratio,
        density=spec.density,
        device=device,
        gravity=spec.gravity,
        boundary_width=2,
        grid_damping=1.0,
    )
    # Time-varying fields: x, v, F, C, grid buffers.
    state = BSTMPMState.create(model, particle_x_np, spec.spacing)
    # Newton-native solver object. After patching, users import it from newton.solvers.
    solver = SolverBSTMPM(model, config=config, device=device)

    if enable_static_cylinder:
        solver.setup_collider(
            collider_data=BSTColliderData.single_cylinder(
                device=device,
                radius=spec.static_cylinder_radius,
                half_length=spec.static_cylinder_half_length,
                pos=spec.static_cylinder_pos,
                rot=(0.0, 0.0, 0.0, 1.0),
                friction=0.2,
                margin=0.001,
            )
        )

    if solver.config.enable_bottom_fix:
        solver.set_bottom_fixed_particles(
            state,
            particle_x_np=particle_x_np,
            bottom_z=float(spec.origin[2]),
            thickness=solver.config.bottom_fix_thickness,
        )

    solver.initialize(state)
    return model, state, solver, particle_x_np
