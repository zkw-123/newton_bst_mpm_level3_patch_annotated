"""Material constitutive laws for BST-MPM.

数学角色：从 deformation gradient F 计算 soft-tissue stress sigma。当前包含 Neo-Hookean 和 small-strain linear elastic 两种模型。
"""

import warp as wp

from .common import mat33_identity
from ..mpm_model import MATERIAL_LINEAR_ELASTIC, MATERIAL_NEO_HOOKEAN


# Neo-Hookean-like stress from deformation gradient.
# J = det(F), b = F F^T, sigma = mu(b-I) + lambda log(J) I.
@wp.func
def compute_neo_hookean_stress(F: wp.mat33, lam: float, mu: float) -> wp.mat33:
    # J measures local volume change; J=1 means locally volume-preserving.
    J = wp.determinant(F)
    if J < 1.0e-6:
        J = 1.0e-6

    I = mat33_identity()
    # Left Cauchy-Green tensor, containing stretch/shear information.
    b = F * wp.transpose(F)
    return mu * (b - I) + lam * wp.log(J) * I


# Small-strain linear elastic stress. Useful only for relatively small deformation.
@wp.func
def compute_linear_elastic_stress(F: wp.mat33, lam: float, mu: float) -> wp.mat33:
    I = mat33_identity()
    # Engineering strain approximation: eps = sym(F) - I.
    eps = 0.5 * (F + wp.transpose(F)) - I
    trace_eps = eps[0, 0] + eps[1, 1] + eps[2, 2]
    return 2.0 * mu * eps + lam * trace_eps * I


# Dispatch material model according to per-particle material_type.
@wp.func
def compute_material_stress(
    F: wp.mat33,
    material_type: int,
    params0: wp.vec4,
) -> wp.mat33:
    lam = params0[0]
    mu = params0[1]

    if material_type == MATERIAL_LINEAR_ELASTIC:
        return compute_linear_elastic_stress(F, lam, mu)

    if material_type == MATERIAL_NEO_HOOKEAN:
        return compute_neo_hookean_stress(F, lam, mu)

    return compute_neo_hookean_stress(F, lam, mu)
