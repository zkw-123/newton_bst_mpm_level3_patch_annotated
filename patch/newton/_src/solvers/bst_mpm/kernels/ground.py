"""Particle-level ground collision kernel.

数学角色：施加 z >= ground_z 的单边约束，删除向下法向速度，并给切向速度加简化摩擦衰减。
"""

import warp as wp


# Particle-level unilateral ground constraint: z >= ground_z.
@wp.kernel
def particle_ground_collision_kernel(
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_active: wp.array(dtype=wp.int32),
    ground_z: float,
    friction: float,
):
    p = wp.tid()
    if particle_active[p] == 0:
        return

    x = particle_x[p]
    v = particle_v[p]

    # Only correct particles that penetrated the ground plane.
    if x[2] < ground_z:
        vx = v[0]
        vy = v[1]
        vz = v[2]

        # Delete downward normal velocity; apply simple Coulomb-like tangential damping.
        if vz < 0.0:
            tangential_scale = wp.max(0.0, 1.0 - friction)
            vx = vx * tangential_scale
            vy = vy * tangential_scale
            vz = 0.0

        # Clamp position exactly to the ground plane.
        particle_x[p] = wp.vec3(x[0], x[1], ground_z)
        particle_v[p] = wp.vec3(vx, vy, vz)
