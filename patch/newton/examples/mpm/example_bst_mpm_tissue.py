# SPDX-License-Identifier: Apache-2.0
"""Annotated Newton Level-3 BST-MPM standalone tissue example.

Run after applying the level-3 patch:

    python -m newton.examples.mpm.example_bst_mpm_tissue --device cuda:0 --steps 300

This example deliberately imports BST-MPM directly from ``newton.solvers``.
That is the Level-3 requirement: the solver is part of the Newton package,
not an external ROS/ament package.
"""

from __future__ import annotations

import argparse

import newton
from newton.solvers import BSTMPMConfig, TissueBlockSpec, create_tissue_block_solver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--dt", type=float, default=5.0e-4)
    args = parser.parse_args()

    # TissueBlockSpec contains both physical block geometry and numerical grid settings.
    # Particles live in [origin, origin+size); the background grid covers a larger domain.
    spec = TissueBlockSpec(
        origin=(1.0, 1.0, 0.0),
        size=(0.032, 0.032, 0.020),
        spacing=0.002,
        grid_size=(96, 96, 96),
        grid_min=(0.96, 0.96, -0.02),
        dx=0.002,
        young_modulus=1.0e5,
        poisson_ratio=0.45,
        density=1000.0,
        gravity=(0.0, 0.0, -9.81),
        static_cylinder_pos=(1.12, 1.12, 0.04),
        static_cylinder_radius=0.006,
        static_cylinder_half_length=0.04,
    )

    # Runtime options controlling time step limit, bottom fixation, and ground collision.
    config = BSTMPMConfig(
        dt_max=5.0e-4,
        enable_bottom_fix=True,
        bottom_fix_thickness=0.0021,
        enable_ground_collision=True,
        ground_z=0.0,
        ground_friction=0.2,
    )

    # Factory creates Newton-native model/state/solver objects and initializes them.
    model, state, solver, particle_x_np = create_tissue_block_solver(
        spec=spec,
        device=args.device,
        config=config,
        enable_static_cylinder=True,
    )

    # fixed_count is diagnostic only; fixed particles implement a Dirichlet boundary.
    fixed_count = int(state.particle_fixed.numpy().sum()) if hasattr(state, "particle_fixed") else state.fixed_particle_count

    print("=== Newton Level-3 BST-MPM standalone tissue ===")
    print(f"newton={getattr(newton, '__version__', 'unknown')}")
    print(f"device={args.device}")
    print(f"particles={model.particle_count}")
    print(f"grid={model.grid_size}, dx={model.dx}, grid_min={model.grid_min}")
    print(f"bottom_fixed={fixed_count}")
    print(f"ground_collision={config.enable_ground_collision}, ground_z={config.ground_z}")

    for step in range(args.steps):
        # Level-3 call: BST-MPM is stepped as a Newton solver.
        solver.step(state, state, control=None, contacts=None, dt=args.dt)
        if step % 60 == 0:
            d = solver.collect_diagnostics(state)
            print(
                f"step={step:04d} "
                f"x_min={d['x_min']} "
                f"x_max={d['x_max']} "
                f"v_max={d['v_max']:.6f} "
                f"detF=[{d['det_f_min']:.6f},{d['det_f_max']:.6f}] "
                f"nan={d['nan_count']} "
                f"failed={d['failed']}"
            )


if __name__ == "__main__":
    main()
