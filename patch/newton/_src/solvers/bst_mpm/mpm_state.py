"""Time-varying state data for Newton Level-3 BST-MPM.

数学角色：保存粒子位置/速度/质量/体积/F/C、材料参数、active mask，以及每步临时 grid_v/grid_m。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import warp as wp

from .mpm_model import BSTMPMModel


@dataclass
class BSTMPMState:
    """Time-varying BST-MPM state.

    Naming follows Newton where possible: particle_q is exposed as an alias of
    particle_x so viewer code can use a Newton-like field name.
    """

    # Particle position x_p. Also exposed as particle_q for Newton-style viewer compatibility.
    particle_x: wp.array
    particle_mass: wp.array
    particle_v: wp.array
    # Reference volume V_p^0 used to scale stress force in P2G.
    particle_volume0: wp.array
    # Deformation gradient F_p. det(F) tracks local volume ratio.
    particle_F: wp.array
    # APIC affine velocity matrix C_p, approximately local grad(v).
    particle_C: wp.array
    particle_material_type: wp.array
    particle_material_params0: wp.array
    particle_active: wp.array
    # During P2G this stores momentum; after grid_update this stores velocity.
    grid_v: wp.array
    grid_m: wp.array

    fixed_particle_indices: Optional[wp.array] = None
    fixed_particle_x: Optional[wp.array] = None
    fixed_particle_count: int = 0

    @staticmethod
    def create(
        model: BSTMPMModel,
        particle_x_np: np.ndarray,
        particle_spacing: float,
        particle_v_np: Optional[np.ndarray] = None,
    ) -> "BSTMPMState":
        particle_x_np = np.asarray(particle_x_np, dtype=np.float32)
        if particle_x_np.ndim != 2 or particle_x_np.shape[1] != 3:
            raise ValueError("particle_x_np must have shape (N, 3).")

        particle_count = particle_x_np.shape[0]
        if particle_count != model.particle_count:
            raise ValueError(f"particle count mismatch: model={model.particle_count}, input={particle_count}")

        if particle_v_np is None:
            particle_v_np = np.zeros_like(particle_x_np, dtype=np.float32)
        else:
            particle_v_np = np.asarray(particle_v_np, dtype=np.float32)
            if particle_v_np.shape != particle_x_np.shape:
                raise ValueError("particle_v_np must have same shape as particle_x_np.")

        # First estimate: one particle occupies spacing^3 volume; initialize() can refine it.
        particle_volume = float(particle_spacing) ** 3
        particle_mass = float(model.density) * particle_volume

        # Initialize all F_p to identity matrices: undeformed tissue.
        F_np = np.zeros((particle_count, 3, 3), dtype=np.float32)
        F_np[:, 0, 0] = 1.0
        F_np[:, 1, 1] = 1.0
        F_np[:, 2, 2] = 1.0

        C_np = np.zeros((particle_count, 3, 3), dtype=np.float32)
        mass_np = np.full(particle_count, particle_mass, dtype=np.float32)
        volume_np = np.full(particle_count, particle_volume, dtype=np.float32)
        active_np = np.ones(particle_count, dtype=np.int32)
        material_type_np = np.full(particle_count, model.default_material_type, dtype=np.int32)
        material_params0_np = np.zeros((particle_count, 4), dtype=np.float32)
        # params0 = [lambda, mu, ...]; kernels read these per particle.
        material_params0_np[:, 0] = model.lam
        material_params0_np[:, 1] = model.mu

        return BSTMPMState(
            particle_x=wp.array(particle_x_np, dtype=wp.vec3, device=model.device),
            particle_mass=wp.array(mass_np, dtype=wp.float32, device=model.device),
            particle_v=wp.array(particle_v_np, dtype=wp.vec3, device=model.device),
            particle_volume0=wp.array(volume_np, dtype=wp.float32, device=model.device),
            particle_F=wp.array(F_np, dtype=wp.mat33, device=model.device),
            particle_C=wp.array(C_np, dtype=wp.mat33, device=model.device),
            particle_material_type=wp.array(material_type_np, dtype=wp.int32, device=model.device),
            particle_material_params0=wp.array(material_params0_np, dtype=wp.vec4, device=model.device),
            particle_active=wp.array(active_np, dtype=wp.int32, device=model.device),
            grid_v=wp.zeros(model.grid_count, dtype=wp.vec3, device=model.device),
            grid_m=wp.zeros(model.grid_count, dtype=wp.float32, device=model.device),
        )

    @property
    def particle_q(self):
        return self.particle_x

    @property
    def particle_qd(self):
        return self.particle_v

    def set_fixed_particles_from_mask(self, fixed_mask_np: np.ndarray, particle_x_np: np.ndarray, device: str) -> int:
        fixed_mask_np = np.asarray(fixed_mask_np, dtype=bool)
        # Convert boolean mask into compact fixed index list for GPU kernel launch.
        fixed_indices_np = np.nonzero(fixed_mask_np)[0].astype(np.int32)
        if fixed_indices_np.size == 0:
            self.fixed_particle_indices = None
            self.fixed_particle_x = None
            self.fixed_particle_count = 0
            return 0

        particle_x_np = np.asarray(particle_x_np, dtype=np.float32)
        fixed_x_np = particle_x_np[fixed_indices_np].copy()
        self.fixed_particle_indices = wp.array(fixed_indices_np, dtype=wp.int32, device=device)
        self.fixed_particle_x = wp.array(fixed_x_np, dtype=wp.vec3, device=device)
        self.fixed_particle_count = int(fixed_indices_np.size)
        return self.fixed_particle_count


# Backward-compatible alias for early prototypes.
BSTMpmState = BSTMPMState
