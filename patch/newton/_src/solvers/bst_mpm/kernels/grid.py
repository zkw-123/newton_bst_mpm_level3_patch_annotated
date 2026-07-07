"""Grid update kernels for BST-MPM.

数学角色：清空背景网格、把 grid momentum 除以 grid mass 得到 velocity，并施加简单计算域边界速度投影。
"""

import warp as wp

from .common import grid_node_world_position, unflatten_grid_index


# Clear temporary background grid before every MPM step.
@wp.kernel
def clear_grid_kernel(
    grid_v: wp.array(dtype=wp.vec3),
    grid_m: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    grid_v[tid] = wp.vec3(0.0, 0.0, 0.0)
    grid_m[tid] = 0.0


# Project grid velocity so boundary nodes cannot move outward from the computational domain.
@wp.func
def apply_grid_boundary(
    v: wp.vec3,
    i: int,
    j: int,
    k: int,
    nx: int,
    ny: int,
    nz: int,
    boundary_width: int,
) -> wp.vec3:
    out_v = v

    if i < boundary_width and out_v[0] < 0.0:
        out_v = wp.vec3(0.0, out_v[1], out_v[2])
    if i > nx - boundary_width - 1 and out_v[0] > 0.0:
        out_v = wp.vec3(0.0, out_v[1], out_v[2])

    if j < boundary_width and out_v[1] < 0.0:
        out_v = wp.vec3(out_v[0], 0.0, out_v[2])
    if j > ny - boundary_width - 1 and out_v[1] > 0.0:
        out_v = wp.vec3(out_v[0], 0.0, out_v[2])

    if k < boundary_width and out_v[2] < 0.0:
        out_v = wp.vec3(out_v[0], out_v[1], 0.0)
    if k > nz - boundary_width - 1 and out_v[2] > 0.0:
        out_v = wp.vec3(out_v[0], out_v[1], 0.0)

    return out_v


# Convert grid momentum to grid velocity and apply numerical/boundary damping.
@wp.kernel
def grid_update_kernel(
    grid_v: wp.array(dtype=wp.vec3),
    grid_m: wp.array(dtype=wp.float32),
    grid_min: wp.vec3,
    dx: float,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
    boundary_width: int,
    grid_damping: float,
):
    tid = wp.tid()
    mass = grid_m[tid]

    if mass < 1.0e-8:
        return

    idx = unflatten_grid_index(tid, nx, ny)
    i = idx[0]
    j = idx[1]
    k = idx[2]

    # P2G stores momentum p_i; velocity is v_i = p_i / m_i.
    v = grid_v[tid] / mass
    # Optional global damping on grid velocity; default 1.0 means no damping.
    v = v * grid_damping
    v = apply_grid_boundary(v, i, j, k, nx, ny, nz, boundary_width)
    grid_v[tid] = v
