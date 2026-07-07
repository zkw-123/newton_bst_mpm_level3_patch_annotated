"""Cutting placeholder for future BST-MPM slicer logic.

数学角色：当前不执行切割。未来会根据 cutter/slicer surface 判断 particle-node 是否跨切割面，并阻断 P2G/G2P transfer。
"""

import warp as wp


# Placeholder: current solver never blocks particle-node transfer across a cutting plane.
@wp.func
def check_on_different_sides_disabled(particle_pos: wp.vec3, node_pos: wp.vec3) -> bool:
    # Always false means P2G/G2P weights are never zeroed by slicer geometry.
    return False


# TODO Phase E:
# - implement quad_slicer_sdf()
# - implement ring_edge_slicer_sdf()
# - implement check_on_different_sides()
# - call it in P2G and G2P transfer loops
