"""Cylinder collider contact kernels for BST-MPM.

数学角色：使用圆柱 signed distance function 检测接触，并通过 velocity projection
删除向 collider 内部的相对法向速度。

当前接触是速度投影模型：不是 penalty force，也不是 LCP/contact impulse solver。
"""

import warp as wp

from .common import grid_node_world_position, unflatten_grid_index
from .grid import apply_grid_boundary
from ..mpm_model import COLLIDER_CYLINDER


# Signed distance to a finite cylinder in local cylinder coordinates.
@wp.func
def cylinder_sdf_local(p: wp.vec3, radius: float, half_length: float) -> float:
    # radial: distance outside cylindrical side surface.
    radial = wp.sqrt(p[0] * p[0] + p[1] * p[1]) - radius
    # axial: distance outside cylinder end caps.
    axial = wp.abs(p[2]) - half_length

    # Outside distance combines radial/cap excesses.
    ox = wp.max(radial, 0.0)
    oy = wp.max(axial, 0.0)
    outside = wp.sqrt(ox * ox + oy * oy)

    # Inside term gives negative distance when the point is inside the cylinder.
    inside = wp.min(wp.max(radial, axial), 0.0)
    return outside + inside


# Approximate outward normal of the closest cylinder surface in local coordinates.
@wp.func
def cylinder_normal_local(p: wp.vec3, radius: float, half_length: float) -> wp.vec3:
    radial_len = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    radial = radial_len - radius
    axial = wp.abs(p[2]) - half_length

    # Side wall is closer / more violated.
    if radial > axial:
        if radial_len < 1.0e-8:
            return wp.vec3(1.0, 0.0, 0.0)
        return wp.vec3(p[0] / radial_len, p[1] / radial_len, 0.0)

    # Cap normal.
    z_sign = 1.0
    if p[2] < 0.0:
        z_sign = -1.0
    return wp.vec3(0.0, 0.0, z_sign)


# Contact resolution by velocity projection.
# If predicted point is inside/near the collider and moving inward, remove inward normal velocity.
@wp.func
def resolve_velocity_against_collider(
    x_pred: wp.vec3,
    v: wp.vec3,
    collider_type: int,
    collider_pos: wp.vec3,
    collider_rot: wp.quat,
    collider_lin_vel: wp.vec3,
    collider_ang_vel: wp.vec3,
    collider_params0: wp.vec4,
    margin: float,
    friction: float,
) -> wp.vec3:
    if collider_type != COLLIDER_CYLINDER:
        return v

    # Transform world point into collider local coordinates for SDF query.
    x_local = wp.quat_rotate_inv(collider_rot, x_pred - collider_pos)
    radius = collider_params0[0]
    half_length = collider_params0[1]
    sdf = cylinder_sdf_local(x_local, radius, half_length)

    # Positive enough SDF: no contact.
    if sdf > margin:
        return v

    n_local = cylinder_normal_local(x_local, radius, half_length)
    n_world = wp.quat_rotate(collider_rot, n_local)

    r = x_pred - collider_pos
    # Rigid-body velocity at contact point: v_c + omega x r.
    collider_v = collider_lin_vel + wp.cross(collider_ang_vel, r)
    rel_v = v - collider_v

    # Normal relative velocity. vn < 0 means moving into the collider.
    vn = wp.dot(rel_v, n_world)
    if vn >= 0.0:
        return v

    # Keep tangential velocity and damp it by friction; delete inward normal component.
    vt = rel_v - vn * n_world
    vt = vt * wp.max(0.0, 1.0 - friction)
    return collider_v + vt


# Apply collider contact at grid nodes. This indirectly affects particles through G2P.
@wp.kernel
def grid_collider_update_kernel(
    grid_v: wp.array(dtype=wp.vec3),
    grid_m: wp.array(dtype=wp.float32),
    collider_type: wp.array(dtype=wp.int32),
    collider_pos: wp.array(dtype=wp.vec3),
    collider_rot: wp.array(dtype=wp.quat),
    collider_lin_vel: wp.array(dtype=wp.vec3),
    collider_ang_vel: wp.array(dtype=wp.vec3),
    collider_params0: wp.array(dtype=wp.vec4),
    collider_friction: wp.array(dtype=wp.float32),
    collider_margin: wp.array(dtype=wp.float32),
    collider_count: int,
    grid_min: wp.vec3,
    dx: float,
    dt: float,
    nx: int,
    ny: int,
    nz: int,
    boundary_width: int,
):
    tid = wp.tid()
    mass = grid_m[tid]

    if mass < 1.0e-8:
        return

    idx = unflatten_grid_index(tid, nx, ny)
    i = idx[0]
    j = idx[1]
    k = idx[2]

    x_node = grid_node_world_position(i, j, k, grid_min, dx)
    v = grid_v[tid]
    # Predict where this grid node velocity would move over dt, then test contact there.
    x_pred = x_node + v * dt

    for c in range(collider_count):
        v = resolve_velocity_against_collider(
            x_pred,
            v,
            collider_type[c],
            collider_pos[c],
            collider_rot[c],
            collider_lin_vel[c],
            collider_ang_vel[c],
            collider_params0[c],
            collider_margin[c],
            collider_friction[c],
        )

    v = apply_grid_boundary(v, i, j, k, nx, ny, nz, boundary_width)
    grid_v[tid] = v


# Optional stronger particle-level collider correction. Disabled by default.
@wp.kernel
def particle_collider_update_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_active: wp.array(dtype=wp.int32),
    collider_type: wp.array(dtype=wp.int32),
    collider_pos: wp.array(dtype=wp.vec3),
    collider_rot: wp.array(dtype=wp.quat),
    collider_lin_vel: wp.array(dtype=wp.vec3),
    collider_ang_vel: wp.array(dtype=wp.vec3),
    collider_params0: wp.array(dtype=wp.vec4),
    collider_friction: wp.array(dtype=wp.float32),
    collider_margin: wp.array(dtype=wp.float32),
    collider_count: int,
):
    p = wp.tid()

    if particle_active[p] == 0:
        return

    x = particle_x[p]
    v = particle_v[p]

    for c in range(collider_count):
        if collider_type[c] == COLLIDER_CYLINDER:
            # Transform particle position into collider local frame.
            x_local = wp.quat_rotate_inv(collider_rot[c], x - collider_pos[c])
            radius = collider_params0[c][0]
            half_length = collider_params0[c][1]
            sdf = cylinder_sdf_local(x_local, radius, half_length)
            margin = collider_margin[c]

            if sdf < margin:
                n_local = cylinder_normal_local(x_local, radius, half_length)
                n_world = wp.quat_rotate(collider_rot[c], n_local)

                # Position projection: push particle to the collider margin surface.
                x = x + (margin - sdf) * n_world

                r = x - collider_pos[c]
                collider_v = collider_lin_vel[c] + wp.cross(collider_ang_vel[c], r)
                rel_v = v - collider_v

                # Normal relative velocity. vn < 0 means moving into the collider.
                vn = wp.dot(rel_v, n_world)
                if vn < 0.0:
                    # Keep tangential velocity and damp it by friction; delete inward normal component.
                    vt = rel_v - vn * n_world
                    vt = vt * wp.max(0.0, 1.0 - collider_friction[c])
                    v = collider_v + vt

    particle_x[p] = x
    particle_v[p] = v
