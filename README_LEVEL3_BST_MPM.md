# Newton Level-3 BST-MPM Patch — Annotated Version

BST-MPM means **Biological Soft Tissue Material Point Method**.

This annotated package patches Newton itself so the solver can be imported from Newton:

```python
from newton.solvers import SolverBSTMPM, BSTMPMConfig
```

This is Level-3 integration: the solver source lives under Newton internals, not in a ROS bridge or a separate ament package.

## Main additions

```text
newton/_src/solvers/bst_mpm/
newton/examples/mpm/example_bst_mpm_tissue.py
```

The source files include explanatory comments for:

- APIC/MLS-MPM transfer
- Neo-Hookean / linear elastic stress
- P2G and G2P math
- grid boundary projection
- cylinder SDF contact
- ground collision
- bottom fixed particle constraint
- current coupling skeleton and future live-cutter coupling

## Apply patch

```bash
cd /workspace
sudo python3 /workspace/newton_bst_mpm_level3_patch_annotated/tools/apply_level3_patch.py --target auto
```

Or patch a source-tree Newton package:

```bash
python3 /workspace/newton_bst_mpm_level3_patch_annotated/tools/apply_level3_patch.py   --target /workspace/src/newton/newton
```

## Test import

```bash
python3 - <<'PY'
from newton.solvers import SolverBSTMPM, BSTMPMConfig, TissueBlockSpec, create_tissue_block_solver
print(SolverBSTMPM)
print(BSTMPMConfig())
print(TissueBlockSpec)
print(create_tissue_block_solver)
PY
```

## Run standalone tissue example

```bash
python3 -m newton.examples.mpm.example_bst_mpm_tissue --device cuda:0 --steps 300
```

Expected result:

```text
failed=False
nan=0
x_min z = 0.0
```

## Current limitations

Implemented:

```text
APIC/MLS-MPM style transfer
Neo-Hookean / linear elastic stress
grid-level cylinder contact
particle ground collision
bottom fixed particles
Newton public solver export
```

Not implemented yet:

```text
Newton body_q/body_qd driven live cutter collider
two-way MPM contact impulse feedback
cutting / tissue damage / transfer blocking
heterogeneous organ material map
```

---

## Original README content kept below

# Newton Level-3 BST-MPM Patch

This patch installs BST-MPM directly inside the `newton` Python package:

```text
newton/_src/solvers/bst_mpm/
newton/_src/solvers/__init__.py
newton/solvers.py
newton/examples/mpm/example_bst_mpm_tissue.py
```

After applying, the solver is imported from Newton itself:

```python
from newton.solvers import SolverBSTMPM, BSTMPMConfig
```

No ROS package or external `newton_bst_mpm` package is required.

## Apply to current installed Newton

```bash
cd /workspace
python3 /mnt/data/newton_bst_mpm_level3_patch/tools/apply_level3_patch.py --target auto
```

## Apply to a Newton source checkout

```bash
python3 /mnt/data/newton_bst_mpm_level3_patch/tools/apply_level3_patch.py \
  --target /workspace/src/newton/newton
```

The `--target` must point to the Python package directory that contains:

```text
solvers.py
_src/solvers/__init__.py
```

## Smoke test

```bash
python3 - <<'PY'
from newton.solvers import SolverBSTMPM, BSTMPMConfig, TissueBlockSpec, create_tissue_block_solver
print(SolverBSTMPM)
print(BSTMPMConfig())
PY
```

## Standalone test

```bash
python3 -m newton.examples.mpm.example_bst_mpm_tissue --device cuda:0 --steps 300
```

Expected:

```text
failed=False
nan=0
x_min z = 0.0
```

## What this patch does

- Adds `SolverBSTMPM` as a Newton-exported solver.
- Adds `BSTMPMConfig`, `BSTMPMModel`, `BSTMPMState`, `BSTColliderData`.
- Adds BST-MPM kernels under `newton._src.solvers.bst_mpm.kernels`.
- Adds bottom-fixed particles and ground collision.
- Adds a Newton example using `from newton.solvers import SolverBSTMPM`.

## Current limitations

- It is a Level-3 source patch, but Phase-1 functionality.
- It does not yet parse Newton rigid shapes into live MPM colliders.
- It does not yet implement two-way impulse feedback.
- It does not yet implement cutting/damage.
