"""Particle-to-grid transfer kernel.

数学角色：将粒子质量、动量、APIC 仿射速度项、材料应力项转移到背景网格节点。P2G 后 grid_v 暂存的是 momentum，不是 velocity。
"""

import warp as wp

from .common import grid_index, grid_node_world_position, outer_product, quadratic_weight
from .material import compute_material_stress


# Particle-to-grid transfer.
# Output grid_v stores momentum first; grid_update_kernel later divides by grid_m.
@wp.kernel
def p2g_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_v: wp.array(dtype=wp.vec3),
    particle_volume0: wp.array(dtype=wp.float32),
    particle_F: wp.array(dtype=wp.mat33),
    particle_C: wp.array(dtype=wp.mat33),
    particle_material_type: wp.array(dtype=wp.int32),
    particle_material_params0: wp.array(dtype=wp.vec4),
    particle_active: wp.array(dtype=wp.int32),
    grid_v: wp.array(dtype=wp.vec3),
    grid_m: wp.array(dtype=wp.float32),
    grid_min: wp.vec3,
    gravity: wp.vec3,
    dx: float,
    inv_dx: float,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()

    if particle_active[p] == 0:
        return

    xp = particle_x[p]
    mp = particle_mass[p]
    # Explicit gravity update: v_bar = v_p + g * dt.
    vp = particle_v[p] + gravity * dt
    Fp = particle_F[p]
    Cp = particle_C[p]
    volume0 = particle_volume0[p]

    # Convert particle position to grid coordinate; support is 3x3x3 nodes.
    scaled = (xp - grid_min) * inv_dx
    base_x = int(scaled[0] - 0.5)
    base_y = int(scaled[1] - 0.5)
    base_z = int(scaled[2] - 0.5)

    fx = scaled - wp.vec3(float(base_x), float(base_y), float(base_z))
    wx = quadratic_weight(fx[0])
    wy = quadratic_weight(fx[1])
    wz = quadratic_weight(fx[2])

    # Constitutive law: stress sigma(F_p) from deformation gradient.
    stress = compute_material_stress(
        Fp,
        particle_material_type[p],
        particle_material_params0[p],
    )

    # MLS-MPM/APIC stress contribution.
    # Negative sign gives restoring internal force; inv_dx^2 comes from B-spline gradient scaling.
    stress_term = -4.0 * inv_dx * inv_dx * dt * volume0 * stress
    # Total affine matrix = internal-stress momentum correction + APIC affine velocity term.
    affine = stress_term + mp * Cp

    for i in range(3):
        for j in range(3):
            for k in range(3):
                gx = base_x + i
                gy = base_y + j
                gz = base_z + k

                if gx < 0 or gx >= nx or gy < 0 or gy >= ny or gz < 0 or gz >= nz:
                    continue

                weight = wx[i] * wy[j] * wz[k]
                node_pos = grid_node_world_position(gx, gy, gz, grid_min, dx)
                dpos = node_pos - xp
                # Momentum contribution: w_ip [m_p v_bar + A_p (x_i - x_p)].
                momentum = weight * (mp * vp + affine * dpos)
                mass = weight * mp
                index = grid_index(gx, gy, gz, nx, ny)

                # atomic_add because many particles scatter to the same grid node.
                wp.atomic_add(grid_v, index, momentum)
                wp.atomic_add(grid_m, index, mass)
