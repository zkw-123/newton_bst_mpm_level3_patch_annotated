"""Common Warp math utilities for BST-MPM.

数学角色：三维网格索引、一维数组展开/反展开、quadratic B-spline 权重、外积、单位矩阵等。
这些函数本身不推进物理状态，而是 P2G/G2P/contact 等 kernel 的基础算子。
"""

import warp as wp


# 3D grid index -> 1D buffer index: i + nx * (j + ny * k).
@wp.func
def grid_index(i: int, j: int, k: int, nx: int, ny: int) -> int:
    return i + nx * (j + ny * k)


# 1D thread id -> 3D grid index. Used when one Warp thread owns one grid node.
@wp.func
def unflatten_grid_index(tid: int, nx: int, ny: int) -> wp.vec3i:
    k = tid / (nx * ny)
    rem = tid - k * nx * ny
    j = rem / nx
    i = rem - j * nx
    return wp.vec3i(i, j, k)


# Grid node coordinate in world frame: x_i = grid_min + dx * [i, j, k].
@wp.func
def grid_node_world_position(
    i: int,
    j: int,
    k: int,
    grid_min: wp.vec3,
    dx: float,
) -> wp.vec3:
    return grid_min + wp.vec3(float(i), float(j), float(k)) * dx


# Quadratic B-spline weights for one axis. 3D weight is wx[i] * wy[j] * wz[k].
@wp.func
def quadratic_weight(f: float) -> wp.vec3:
    return wp.vec3(
        0.5 * (1.5 - f) * (1.5 - f),
        0.75 - (f - 1.0) * (f - 1.0),
        0.5 * (f - 0.5) * (f - 0.5),
    )


# Outer product a ⊗ b. In APIC this forms v_i (x_i - x_p)^T.
@wp.func
def outer_product(a: wp.vec3, b: wp.vec3) -> wp.mat33:
    return wp.mat33(
        a[0] * b[0], a[0] * b[1], a[0] * b[2],
        a[1] * b[0], a[1] * b[1], a[1] * b[2],
        a[2] * b[0], a[2] * b[1], a[2] * b[2],
    )


# Identity matrix I, used for F initialization and F <- (I + dt*C)F.
@wp.func
def mat33_identity() -> wp.mat33:
    return wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )


@wp.func
def clamp_min(x: float, lo: float) -> float:
    if x < lo:
        return lo
    return x


# Numerically safe vector normalization. Returns 0 for near-zero length.
@wp.func
def safe_normalize(v: wp.vec3) -> wp.vec3:
    l = wp.length(v)
    if l < 1.0e-8:
        return wp.vec3(0.0, 0.0, 0.0)
    return v / l
