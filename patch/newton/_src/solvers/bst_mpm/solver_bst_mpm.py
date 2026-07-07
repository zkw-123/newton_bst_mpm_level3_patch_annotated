"""Newton-native SolverBSTMPM implementation.

数学角色：把 fixed → P2G → grid update → contact → G2P → ground/fixed → diagnostics 串成 Newton SolverBase 风格 step 接口。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import warp as wp

from ..solver import SolverBase
from .collider_data import BSTColliderData
from .kernels.contact import grid_collider_update_kernel, particle_collider_update_kernel
from .kernels.fixed import pin_particles_kernel
from .kernels.g2p import g2p_kernel
from .kernels.grid import clear_grid_kernel, grid_update_kernel
from .kernels.ground import particle_ground_collision_kernel
from .kernels.init import compute_initial_grid_mass_kernel, compute_initial_volume_kernel, initialize_F_kernel
from .kernels.p2g import p2g_kernel
from .mpm_model import BSTMPMModel
from .mpm_state import BSTMPMState


@dataclass
class BSTMPMConfig:
    """Runtime options for SolverBSTMPM.

    The naming intentionally mirrors Newton's SolverImplicitMPM pattern:
    construct Config, pass it to the solver, call solver.step(state_0, state_1,
    control, contacts, dt). Phase 1 supports in-place state stepping only.
    """

    dt_max: float = 5.0e-4
    enable_particle_collision: bool = False
    enable_bottom_fix: bool = True
    bottom_fix_thickness: float = 0.0021
    enable_ground_collision: bool = True
    ground_z: float = 0.0
    ground_friction: float = 0.2
    compute_initial_volume: bool = True
    stop_on_instability: bool = True
    max_abs_position: float = 2.0
    max_velocity: float = 20.0
    min_det_f: float = 1.0e-6
    max_det_f: float = 20.0


class SolverBSTMPM(SolverBase):
    """Newton-BST-MPM MPM solver prototype.

    This is the first Newton-native layer: the solver owns MPM stepping,
    fixed-particle constraints, diagnostics, and collider buffers. It follows
    Newton's solver call shape, while still using the migrated BST-MPM-style
    explicit MPM kernels under the hood.

    Current phase:
        - one-way MPM stepping inside a Newton simulation loop
        - static collider support
        - bottom fixed particles
        - Newton-style API surface

    Later phases:
        - setup_collider(model=robot_model) reads Newton rigid shapes
        - body_q/body_qd-driven cutter collider
        - contact impulse return for two-way coupling
        - BST-MPM slicer/cutting damage state
    """

    Config = BSTMPMConfig

    def __init__(self, model: BSTMPMModel, config: Optional[BSTMPMConfig] = None, device: Optional[str] = None):
        super().__init__(model)
        self.config = config if config is not None else BSTMPMConfig()
        self.device = str(device if device is not None else model.device)
        self.collider_data = BSTColliderData.empty(self.device)
        self.collider_body_index = wp.array(np.full(1, -1, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.total_steps = 0
        self.failed = False
        self.last_dt = 0.0
        self.last_diagnostics = {}

    @staticmethod
    def register_custom_attributes(builder) -> None:
        """Compatibility hook matching Newton's SolverImplicitMPM examples.

        Our first package does not depend on Newton's custom-attribute registry.
        The method exists so code can call it before adding particles, just like
        official Newton MPM examples do. Future versions can register tissue
        material parameters here when using Newton ModelBuilder particle fields.
        """
        if builder is None:
            return
        # Deliberately no-op for Phase 1.
        return

    def setup_collider(self, model=None, collider_data: Optional[BSTColliderData] = None) -> None:
        """Attach MPM colliders.

        Official Newton MPM uses setup_collider(model=rigid_model) to read rigid
        colliders from a separate rigid-body model. Phase 1 accepts explicit
        BSTColliderData. Passing a Newton model is recorded but not yet used.
        """
        if collider_data is not None:
            self.collider_data = collider_data
            return
        if model is not None:
            # Phase 2: inspect Newton model.shape_* and body_q to build live collider bindings.
            self.newton_collider_model = model
            return
        self.collider_data = BSTColliderData.empty(self.device)

    def set_static_cylinder(
        self,
        radius: float,
        half_length: float,
        pos: Tuple[float, float, float],
        rot: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        friction: float = 0.2,
        margin: float = 0.001,
    ) -> None:
        self.collider_data = BSTColliderData.single_cylinder(
            device=self.device,
            radius=radius,
            half_length=half_length,
            pos=pos,
            rot=rot,
            friction=friction,
            margin=margin,
        )

    # Initialize F/C, reference volume V0, and fixed particles before time stepping.
    def initialize(self, state: BSTMPMState) -> None:
        nx, ny, nz = self.model.grid_size

        # 1) F_p = I, C_p = 0 for every particle.
        wp.launch(
            initialize_F_kernel,
            dim=self.model.particle_count,
            inputs=[state.particle_F, state.particle_C],
            device=self.device,
        )

        if not self.config.compute_initial_volume:
            return

        # 2) Clear temporary grid before initial mass scatter.
        # Clear temporary grid buffers.
        wp.launch(clear_grid_kernel, dim=self.model.grid_count, inputs=[state.grid_v, state.grid_m], device=self.device)

        # 3) Build grid mass field m_i = sum_p w_ip m_p.
        wp.launch(
            compute_initial_grid_mass_kernel,
            dim=self.model.particle_count,
            inputs=[
                state.particle_x,
                state.particle_mass,
                state.particle_active,
                state.grid_m,
                self.model.grid_min_vec3,
                self.model.dx,
                self.model.inv_dx,
                nx,
                ny,
                nz,
            ],
            device=self.device,
        )

        # 4) Estimate rho_p^0 from grid mass and set V_p^0 = m_p/rho_p^0.
        wp.launch(
            compute_initial_volume_kernel,
            dim=self.model.particle_count,
            inputs=[
                state.particle_x,
                state.particle_mass,
                state.particle_volume0,
                state.particle_active,
                state.grid_m,
                self.model.grid_min_vec3,
                self.model.dx,
                self.model.inv_dx,
                nx,
                ny,
                nz,
            ],
            device=self.device,
        )

        self.apply_fixed_particles(state)

    def set_bottom_fixed_particles(
        self,
        state: BSTMPMState,
        particle_x_np: np.ndarray,
        bottom_z: float,
        thickness: Optional[float] = None,
    ) -> int:
        thickness = float(self.config.bottom_fix_thickness if thickness is None else thickness)
        threshold_z = float(bottom_z) + thickness
        fixed_mask = np.asarray(particle_x_np)[:, 2] <= threshold_z
        count = state.set_fixed_particles_from_mask(fixed_mask, particle_x_np, device=self.device)
        self.apply_fixed_particles(state)
        return count

    def apply_fixed_particles(self, state: BSTMPMState) -> None:
        if not self.config.enable_bottom_fix:
            return
        if state.fixed_particle_count <= 0:
            return
        if state.fixed_particle_indices is None or state.fixed_particle_x is None:
            return
        wp.launch(
            pin_particles_kernel,
            dim=state.fixed_particle_count,
            inputs=[
                state.fixed_particle_indices,
                state.fixed_particle_x,
                state.particle_x,
                state.particle_v,
                state.particle_F,
                state.particle_C,
            ],
            device=self.device,
        )

    def apply_ground_collision(self, state: BSTMPMState) -> None:
        if not self.config.enable_ground_collision:
            return
        wp.launch(
            particle_ground_collision_kernel,
            dim=self.model.particle_count,
            inputs=[
                state.particle_x,
                state.particle_v,
                state.particle_active,
                float(self.config.ground_z),
                float(self.config.ground_friction),
            ],
            device=self.device,
        )

    # Newton SolverBase-compatible time step.
    # Current implementation is in-place only: state_out must be state_in or None.
    def step(
        self,
        state_in: BSTMPMState,
        state_out: Optional[BSTMPMState] = None,
        control=None,
        contacts=None,
        dt: float = 0.0,
    ) -> None:
        if self.failed and self.config.stop_on_instability:
            return
        if state_out is not None and state_out is not state_in:
            raise NotImplementedError("Phase 1 SolverBSTMPM supports in-place state stepping only.")

        state = state_in
        # Clamp dt for explicit MPM stability.
        dt_eff = min(float(dt), float(self.config.dt_max)) if self.config.dt_max > 0.0 else float(dt)
        self.last_dt = dt_eff

        # Enforce bottom Dirichlet boundary before and after physical update.
        self.apply_fixed_particles(state)
        self._step_in_place(state, dt_eff)
        # Particle-level unilateral z >= ground_z constraint.
        self.apply_ground_collision(state)
        self.apply_fixed_particles(state)
        self.total_steps += 1

        if self.config.stop_on_instability:
            d = self.collect_diagnostics(state)
            self.last_diagnostics = d
            failed = (
                d["nan_count"] > 0
                or d["max_abs_x"] > self.config.max_abs_position
                or d["v_max"] > self.config.max_velocity
                or d["det_f_min"] <= self.config.min_det_f
                or d["det_f_max"] > self.config.max_det_f
            )
            if failed:
                self.failed = True

    # One explicit BST-MPM step: clear grid -> P2G -> grid update/contact -> G2P -> optional particle contact.
    def _step_in_place(self, state: BSTMPMState, dt: float) -> None:
        nx, ny, nz = self.model.grid_size
        collider_data = self.collider_data if self.collider_data is not None else BSTColliderData.empty(self.device)

        # 2) Clear temporary grid before initial mass scatter.
        # Clear temporary grid buffers.
        wp.launch(clear_grid_kernel, dim=self.model.grid_count, inputs=[state.grid_v, state.grid_m], device=self.device)

        # P2G: particle mass/momentum/stress -> grid mass/momentum.
        wp.launch(
            p2g_kernel,
            dim=self.model.particle_count,
            inputs=[
                state.particle_x,
                state.particle_mass,
                state.particle_v,
                state.particle_volume0,
                state.particle_F,
                state.particle_C,
                state.particle_material_type,
                state.particle_material_params0,
                state.particle_active,
                state.grid_v,
                state.grid_m,
                self.model.grid_min_vec3,
                self.model.gravity_vec3,
                self.model.dx,
                self.model.inv_dx,
                dt,
                nx,
                ny,
                nz,
            ],
            device=self.device,
        )

        # grid_update: grid momentum / mass -> grid velocity, then boundary projection.
        wp.launch(
            grid_update_kernel,
            dim=self.model.grid_count,
            inputs=[
                state.grid_v,
                state.grid_m,
                self.model.grid_min_vec3,
                self.model.dx,
                dt,
                nx,
                ny,
                nz,
                self.model.boundary_width,
                self.model.grid_damping,
            ],
            device=self.device,
        )

        if collider_data.collider_count > 0:
            # Grid-level contact against collider SDF; affects particles later through G2P.
            wp.launch(
                grid_collider_update_kernel,
                dim=self.model.grid_count,
                inputs=[
                    state.grid_v,
                    state.grid_m,
                    collider_data.collider_type,
                    collider_data.collider_pos,
                    collider_data.collider_rot,
                    collider_data.collider_lin_vel,
                    collider_data.collider_ang_vel,
                    collider_data.collider_params0,
                    collider_data.collider_friction,
                    collider_data.collider_margin,
                    collider_data.collider_count,
                    self.model.grid_min_vec3,
                    self.model.dx,
                    dt,
                    nx,
                    ny,
                    nz,
                    self.model.boundary_width,
                ],
                device=self.device,
            )

        # G2P: grid velocity -> particle v/x/C/F.
        wp.launch(
            g2p_kernel,
            dim=self.model.particle_count,
            inputs=[
                state.particle_x,
                state.particle_v,
                state.particle_F,
                state.particle_C,
                state.particle_active,
                state.grid_v,
                self.model.grid_min_vec3,
                self.model.dx,
                self.model.inv_dx,
                dt,
                nx,
                ny,
                nz,
            ],
            device=self.device,
        )

        if self.config.enable_particle_collision and collider_data.collider_count > 0:
            # Optional particle-level position/velocity contact correction.
            wp.launch(
                particle_collider_update_kernel,
                dim=self.model.particle_count,
                inputs=[
                    state.particle_x,
                    state.particle_v,
                    state.particle_active,
                    collider_data.collider_type,
                    collider_data.collider_pos,
                    collider_data.collider_rot,
                    collider_data.collider_lin_vel,
                    collider_data.collider_ang_vel,
                    collider_data.collider_params0,
                    collider_data.collider_friction,
                    collider_data.collider_margin,
                    collider_data.collider_count,
                ],
                device=self.device,
            )

    def collect_collider_impulses(self, state: Optional[BSTMPMState] = None):
        """Compatibility placeholder for Newton two-way coupling examples.

        Phase 1 does not yet accumulate impulses. Return empty arrays with the
        official example's expected tuple shape: impulses, positions, collider_ids.
        """
        impulses = wp.zeros(0, dtype=wp.vec3, device=self.device)
        positions = wp.zeros(0, dtype=wp.vec3, device=self.device)
        ids = wp.zeros(0, dtype=wp.int32, device=self.device)
        return impulses, positions, ids

    # CPU-side diagnostics for numerical stability checks.
    def collect_diagnostics(self, state: BSTMPMState) -> dict:
        x_np = state.particle_x.numpy()
        v_np = state.particle_v.numpy()
        f_np = state.particle_F.numpy()
        det_f = np.linalg.det(f_np)
        nan_count = int(np.isnan(x_np).sum() + np.isnan(v_np).sum() + np.isnan(f_np).sum())
        grid_m_np = state.grid_m.numpy()
        return {
            "x_min": np.min(x_np, axis=0),
            "x_max": np.max(x_np, axis=0),
            "max_abs_x": float(np.max(np.abs(x_np))),
            "v_max": float(np.max(np.linalg.norm(v_np, axis=1))),
            "det_f_min": float(np.min(det_f)),
            "det_f_max": float(np.max(det_f)),
            "grid_m_sum": float(np.sum(grid_m_np)),
            "grid_m_max": float(np.max(grid_m_np)),
            "nan_count": nan_count,
            "failed": self.failed,
            "dt": self.last_dt,
            "total_steps": self.total_steps,
            "fixed_particle_count": state.fixed_particle_count,
            "ground_collision": self.config.enable_ground_collision,
            "ground_z": self.config.ground_z,
        }


# Backward-compatible aliases.
BSTMpmSolver = SolverBSTMPM
BSTMpmConfig = BSTMPMConfig
