# Annotated Newton Level-3 BST-MPM Patch

This package is the commented version of the Newton Level-3 BST-MPM solver patch.

## What is included

- `patch/newton/_src/solvers/bst_mpm/`: Newton-internal BST-MPM solver source.
- `patch/newton/examples/mpm/example_bst_mpm_tissue.py`: standalone Newton example importing from `newton.solvers`.
- `tools/apply_level3_patch.py`: robust patch script; copies the solver, copies the example, and patches public exports.

## Mathematical step order

```text
fixed particles
→ clear grid
→ P2G: particle mass/momentum/stress → grid mass/momentum
→ grid update: momentum/mass → grid velocity
→ grid collider contact: velocity projection using cylinder SDF
→ G2P: grid velocity → particle v, x, C, F
→ ground collision: z >= ground_z
→ fixed particles again
→ diagnostics
```

## Kernel map

| File | Mathematical role |
|---|---|
| `kernels/common.py` | Grid indexing, quadratic B-spline weights, outer product, identity matrix. |
| `kernels/init.py` | Initialize `F=I`, `C=0`, compute grid mass and reference volume `V0`. |
| `kernels/material.py` | Compute stress from `F`, currently Neo-Hookean or linear elastic. |
| `kernels/p2g.py` | Scatter particle mass and momentum to grid, including stress and APIC affine terms. |
| `kernels/grid.py` | Convert grid momentum to velocity and apply computational boundary projection. |
| `kernels/contact.py` | Cylinder SDF contact and velocity projection at grid/particle level. |
| `kernels/g2p.py` | Interpolate grid velocity back to particles, update `x`, `v`, `C`, and `F`. |
| `kernels/ground.py` | Particle-level ground constraint `z >= ground_z`. |
| `kernels/fixed.py` | Bottom fixed particles as a Dirichlet boundary condition. |
| `kernels/cutting.py` | Placeholder; cutting transfer blocking is not implemented yet. |

## Coupling map

| File | Current role | Future role |
|---|---|---|
| `coupling/body_binding.py` | Finds Newton body index from a body name. | Read `body_q/body_qd` each step and update live cutter collider. |
| `coupling/bst_mpm_world.py` | Sequential rigid + MPM world stepping. | Add MPM→rigid contact impulse feedback. |

## Apply

```bash
cd /workspace
unzip /mnt/data/newton_bst_mpm_level3_patch_annotated.zip
sudo python3 /workspace/newton_bst_mpm_level3_patch_annotated/tools/apply_level3_patch.py --target auto
```

## Test

```bash
python3 - <<'PY'
from newton.solvers import SolverBSTMPM, BSTMPMConfig, TissueBlockSpec, create_tissue_block_solver
print(SolverBSTMPM)
print(BSTMPMConfig())
print(TissueBlockSpec)
print(create_tissue_block_solver)
PY

python3 -m newton.examples.mpm.example_bst_mpm_tissue --device cuda:0 --steps 300
```
