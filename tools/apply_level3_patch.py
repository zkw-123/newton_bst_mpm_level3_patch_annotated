#!/usr/bin/env python3
"""Apply annotated Level-3 BST-MPM patch into a Newton package.

This script copies the annotated BST-MPM solver into Newton internals and also
patches public exports so the solver can be imported as:

    from newton.solvers import SolverBSTMPM, BSTMPMConfig

Usage:
    sudo python3 tools/apply_level3_patch.py --target auto
    python3 tools/apply_level3_patch.py --target /workspace/src/newton/newton
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

PUBLIC_EXPORT_BLOCK = '''

# BST-MPM: Biological Soft Tissue Material Point Method solver
from ._src.solvers.bst_mpm import (  # noqa: F401
    BSTColliderData,
    BSTMPMConfig,
    BSTMPMModel,
    BSTMPMState,
    SolverBSTMPM,
    TissueBlockSpec,
    build_particle_block,
    create_tissue_block_solver,
)
'''

SRC_EXPORT_BLOCK = '''

# BST-MPM: Biological Soft Tissue Material Point Method solver
from .bst_mpm import (  # noqa: F401
    BSTColliderData,
    BSTMPMConfig,
    BSTMPMModel,
    BSTMPMState,
    SolverBSTMPM,
    TissueBlockSpec,
    build_particle_block,
    create_tissue_block_solver,
)
'''


def resolve_newton_package(target: str) -> Path:
    """Return the actual ``newton`` package directory to patch."""
    if target == "auto":
        mod = importlib.import_module("newton")
        if not getattr(mod, "__file__", None):
            raise RuntimeError("Imported newton has no __file__; cannot patch automatically.")
        return Path(mod.__file__).resolve().parent

    p = Path(target).expanduser().resolve()
    if p.name == "newton" and (p / "__init__.py").exists():
        return p
    if (p / "newton" / "__init__.py").exists():
        return p / "newton"
    raise RuntimeError(f"Target does not look like a Newton package path: {p}")


def append_block_once(path: Path, marker: str, block: str) -> bool:
    """Append an import/export block once; return True if file changed."""
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return False
    path.write_text(text.rstrip() + block + "\n", encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="auto", help="auto, /path/to/newton, or repo root containing newton/")
    args = parser.parse_args()

    patch_root = Path(__file__).resolve().parents[1] / "patch" / "newton"
    newton_pkg = resolve_newton_package(args.target)
    print(f"Newton package: {newton_pkg}")

    src_bst = patch_root / "_src" / "solvers" / "bst_mpm"
    dst_bst = newton_pkg / "_src" / "solvers" / "bst_mpm"
    if dst_bst.exists():
        shutil.rmtree(dst_bst)
    shutil.copytree(src_bst, dst_bst)
    print(f"Copied BST-MPM solver to: {dst_bst}")

    src_example = patch_root / "examples" / "mpm" / "example_bst_mpm_tissue.py"
    dst_example = newton_pkg / "examples" / "mpm" / "example_bst_mpm_tissue.py"
    dst_example.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_example, dst_example)
    print(f"Copied example to: {dst_example}")

    public_solvers = newton_pkg / "solvers.py"
    src_init = newton_pkg / "_src" / "solvers" / "__init__.py"
    changed_public = append_block_once(public_solvers, "SolverBSTMPM", PUBLIC_EXPORT_BLOCK)
    changed_src = append_block_once(src_init, "SolverBSTMPM", SRC_EXPORT_BLOCK)
    print(f"Patched {public_solvers}: {changed_public}")
    print(f"Patched {src_init}: {changed_src}")

    for name in list(sys.modules):
        if name == "newton" or name.startswith("newton."):
            del sys.modules[name]

    print("\nTesting import...")
    from newton.solvers import BSTMPMConfig, SolverBSTMPM, TissueBlockSpec, create_tissue_block_solver

    print("OK")
    print(SolverBSTMPM)
    print(BSTMPMConfig())
    print(TissueBlockSpec)
    print(create_tissue_block_solver)


if __name__ == "__main__":
    main()
