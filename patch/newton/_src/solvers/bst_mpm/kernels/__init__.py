"""BST-MPM Warp kernels.

Each kernel is a GPU function used by SolverBSTMPM. The physical order is fixed -> P2G -> grid update -> contact -> G2P -> ground/fixed.
"""
