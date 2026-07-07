"""Initialization kernels for BST-MPM.

数学角色：初始化 deformation gradient F、APIC affine matrix C，并通过初始 grid mass field 估计每个粒子的 reference volume V0。
"""

import warp as wp

from .common import grid_index, grid_node_world_position, mat33_identity, quadratic_weight


# Initialize each particle with undeformed local material state: F = I, C = 0.
@wp.kernel
def initialize_F_kernel(
    particle_F: wp.array(dtype=wp.mat33),
    particle_C: wp.array(dtype=wp.mat33),
):
    p = wp.tid()
    # F_p maps reference local material coordinates to current coordinates.
    # F_p = I means no initial stretch, compression, or shear.
    particle_F[p] = mat33_identity()
    # C_p is the APIC affine velocity matrix, approximately local velocity gradient.
    particle_C[p] = wp.mat33(0.0)


# Scatter particle mass to grid: m_i = sum_p w_ip * m_p.
# This temporary density field is used only to estimate reference volume V0.
@wp.kernel
def compute_initial_grid_mass_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_active: wp.array(dtype=wp.int32),
    grid_m: wp.array(dtype=wp.float32),
    grid_min: wp.vec3,
    dx: float,
    inv_dx: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()

    if particle_active[p] == 0:
        return

    xp = particle_x[p]
    # Convert world position to grid coordinates: s_p = (x_p - x_min) / dx.
    scaled = (xp - grid_min) * inv_dx
    base_x = int(scaled[0] - 0.5)
    base_y = int(scaled[1] - 0.5)
    base_z = int(scaled[2] - 0.5)

    fx = scaled - wp.vec3(float(base_x), float(base_y), float(base_z))
    wx = quadratic_weight(fx[0])
    wy = quadratic_weight(fx[1])
    wz = quadratic_weight(fx[2])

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
                # Multiple particles can contribute to the same node, so atomic add is required.
                wp.atomic_add(grid_m, index, weight * particle_mass[p])


# Estimate initial particle density from grid mass, then set V0 = m / rho0.
@wp.kernel
def compute_initial_volume_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_volume0: wp.array(dtype=wp.float32),
    particle_active: wp.array(dtype=wp.int32),
    grid_m: wp.array(dtype=wp.float32),
    grid_min: wp.vec3,
    dx: float,
    inv_dx: float,
    nx: int,
    ny: int,
    nz: int,
):
    p = wp.tid()

    if particle_active[p] == 0:
        return

    xp = particle_x[p]
    # Convert world position to grid coordinates: s_p = (x_p - x_min) / dx.
    scaled = (xp - grid_min) * inv_dx
    base_x = int(scaled[0] - 0.5)
    base_y = int(scaled[1] - 0.5)
    base_z = int(scaled[2] - 0.5)

    fx = scaled - wp.vec3(float(base_x), float(base_y), float(base_z))
    wx = quadratic_weight(fx[0])
    wy = quadratic_weight(fx[1])
    wz = quadratic_weight(fx[2])

    # rho_p^0 = sum_i w_ip * m_i / dx^3.
    density = float(0.0)
    min_density = float(1.0e-8)
    cell_volume = dx * dx * dx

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
                density = density + weight * grid_m[index] / cell_volume

    if density < min_density:
        density = min_density

    # Reference volume used in stress force scaling during P2G.
    particle_volume0[p] = particle_mass[p] / density
