"""GPU collider buffer definitions for BST-MPM.

数学角色：把圆柱 collider 的类型、位姿、速度、半径、半长、摩擦、margin 存成 Warp arrays，供 contact kernels 使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import warp as wp

from .mpm_model import COLLIDER_CYLINDER, COLLIDER_NONE


@dataclass
class BSTColliderData:
    """MPM-side collider buffers.

    This object is intentionally small and Warp-array based so it can be filled
    either from static debug parameters or from Newton body_q/body_qd bindings.
    """

    # collider_type[c] selects SDF/contact logic, e.g., COLLIDER_CYLINDER.
    collider_type: wp.array
    # World-space collider position x_c. Future live cutter will update this from Newton body_q.
    collider_pos: wp.array
    collider_rot: wp.array
    # Linear/angular velocity define contact point velocity v_c + omega x r.
    collider_lin_vel: wp.array
    collider_ang_vel: wp.array
    # For cylinder: params0 = [radius, half_length, 0, 0].
    collider_params0: wp.array
    collider_friction: wp.array
    collider_margin: wp.array
    collider_count: int
    device: str

    @staticmethod
    # Empty collider buffer: collider_count=0 means contact kernels are skipped.
    def empty(device: str) -> "BSTColliderData":
        return BSTColliderData(
            collider_type=wp.array(np.zeros(1, dtype=np.int32), dtype=wp.int32, device=device),
            collider_pos=wp.array(np.zeros((1, 3), dtype=np.float32), dtype=wp.vec3, device=device),
            collider_rot=wp.array(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), dtype=wp.quat, device=device),
            collider_lin_vel=wp.array(np.zeros((1, 3), dtype=np.float32), dtype=wp.vec3, device=device),
            collider_ang_vel=wp.array(np.zeros((1, 3), dtype=np.float32), dtype=wp.vec3, device=device),
            collider_params0=wp.array(np.zeros((1, 4), dtype=np.float32), dtype=wp.vec4, device=device),
            collider_friction=wp.array(np.zeros(1, dtype=np.float32), dtype=wp.float32, device=device),
            collider_margin=wp.array(np.zeros(1, dtype=np.float32), dtype=wp.float32, device=device),
            collider_count=0,
            device=device,
        )

    @staticmethod
    # Static finite cylinder helper for standalone tests before live Newton cutter binding.
    def single_cylinder(
        device: str,
        radius: float,
        half_length: float,
        pos: Tuple[float, float, float],
        rot: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        lin_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        ang_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction: float = 0.2,
        margin: float = 0.001,
    ) -> "BSTColliderData":
        params = np.array([[float(radius), float(half_length), 0.0, 0.0]], dtype=np.float32)
        return BSTColliderData(
            collider_type=wp.array(np.array([COLLIDER_CYLINDER], dtype=np.int32), dtype=wp.int32, device=device),
            collider_pos=wp.array(np.asarray([pos], dtype=np.float32), dtype=wp.vec3, device=device),
            collider_rot=wp.array(np.asarray([rot], dtype=np.float32), dtype=wp.quat, device=device),
            collider_lin_vel=wp.array(np.asarray([lin_vel], dtype=np.float32), dtype=wp.vec3, device=device),
            collider_ang_vel=wp.array(np.asarray([ang_vel], dtype=np.float32), dtype=wp.vec3, device=device),
            collider_params0=wp.array(params, dtype=wp.vec4, device=device),
            collider_friction=wp.array(np.array([float(friction)], dtype=np.float32), dtype=wp.float32, device=device),
            collider_margin=wp.array(np.array([float(margin)], dtype=np.float32), dtype=wp.float32, device=device),
            collider_count=1,
            device=device,
        )


# Backward-compatible aliases.
BSTMpmColliderData = BSTColliderData
