"""Fixed-particle Dirichlet boundary kernel.

数学角色：把指定 bottom particles 强制固定在 reference position，并清零速度/局部速度梯度/变形。
"""

import warp as wp


# Dirichlet boundary condition for selected particles: x=x0, v=0, F=I, C=0.
@wp.kernel
def pin_particles_kernel(
    fixed_indices: wp.array(dtype=wp.int32),
    fixed_x: wp.array(dtype=wp.vec3),
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_F: wp.array(dtype=wp.mat33),
    particle_C: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    # fixed_indices maps compact fixed-particle list index -> full particle index.
    p = fixed_indices[i]
    # Reset position to stored reference fixed location every step.
    particle_x[p] = fixed_x[i]
    particle_v[p] = wp.vec3(0.0, 0.0, 0.0)
    particle_F[p] = wp.mat33(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    )
    particle_C[p] = wp.mat33(0.0)
