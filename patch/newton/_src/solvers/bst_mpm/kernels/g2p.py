"""Grid-to-particle transfer kernel.

数学角色：从 grid velocity 插值回粒子速度，更新 APIC affine matrix C、粒子位置 x，以及 deformation gradient F。
"""

import warp as wp

from .common import grid_index, grid_node_world_position, mat33_identity, outer_product, quadratic_weight


# Grid-to-particle transfer.
# Interpolates grid velocity back to particles and updates x, v, C, F.
@wp.kernel
def g2p_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_F: wp.array(dtype=wp.mat33),
    particle_C: wp.array(dtype=wp.mat33),
    particle_active: wp.array(dtype=wp.int32),
    grid_v: wp.array(dtype=wp.vec3),
    grid_min: wp.vec3,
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
    # Same 3x3x3 quadratic B-spline support as P2G.
    scaled = (xp - grid_min) * inv_dx
    base_x = int(scaled[0] - 0.5)
    base_y = int(scaled[1] - 0.5)
    base_z = int(scaled[2] - 0.5)

    fx = scaled - wp.vec3(float(base_x), float(base_y), float(base_z))
    wx = quadratic_weight(fx[0])
    wy = quadratic_weight(fx[1])
    wz = quadratic_weight(fx[2])

    new_v = wp.vec3(0.0, 0.0, 0.0)
    new_C = wp.mat33(0.0)

    for i in range(3):
        for j in range(3):
            for k in range(3):
                gx = base_x + i
                gy = base_y + j
                gz = base_z + k

                if gx < 0 or gx >= nx or gy < 0 or gy >= ny or gz < 0 or gz >= nz:
                    continue

                weight = wx[i] * wy[j] * wz[k]
                index = grid_index(gx, gy, gz, nx, ny)
                node_v = grid_v[index]
                node_pos = grid_node_world_position(gx, gy, gz, grid_min, dx)
                dpos = node_pos - xp

                # v_p^{n+1} = sum_i w_ip v_i.
                new_v = new_v + weight * node_v
                # APIC affine update: C_p approximates local velocity gradient grad(v).
                new_C = new_C + 4.0 * inv_dx * weight * outer_product(node_v, dpos)

    particle_v[p] = new_v
    particle_C[p] = new_C
    # Explicit Euler position update: x^{n+1} = x^n + dt * v^{n+1}.
    particle_x[p] = xp + dt * new_v
    # Deformation update from Fdot = grad(v) F: F^{n+1} = (I + dt*C) F^n.
    particle_F[p] = (mat33_identity() + dt * new_C) * particle_F[p]
