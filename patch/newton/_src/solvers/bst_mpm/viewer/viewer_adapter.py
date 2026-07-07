"""Viewer adapter for logging BST-MPM particles in Newton ViewerGL.

数学角色：无物理计算，只把 particle_q 作为 point cloud 传给 viewer。
"""

from __future__ import annotations

import warp as wp


# Adapter hides API differences between Newton ViewerGL versions.
class NewtonBSTViewerAdapter:
    """Small compatibility layer for Newton ViewerGL point logging."""

    def __init__(self, path: str = "/bst/tissue_particles", radius: float = 0.0015):
        self.path = path
        self.radius = radius
        self._signature = None
        self._colors = None

    # Log tissue particles as a point cloud. This is visualization only.
    def log_particles(self, viewer, model, state, hidden: bool = False) -> None:
        if not hasattr(viewer, "log_points"):
            return

        # Allocate constant per-particle color once on the same device as the model.
        if self._colors is None:
            self._colors = wp.full(model.particle_count, value=wp.vec3(0.6, 0.8, 1.0), dtype=wp.vec3, device=model.device)

        if self._signature == "new":
            viewer.log_points(
                self.path,
                points=state.particle_q,
                radii=model.particle_radius,
                colors=self._colors,
                hidden=hidden,
            )
            return
        if self._signature == "legacy":
            viewer.log_points(self.path, state.particle_q)
            return

        try:
            viewer.log_points(
                self.path,
                points=state.particle_q,
                radii=model.particle_radius,
                colors=self._colors,
                hidden=hidden,
            )
            self._signature = "new"
            return
        except TypeError:
            pass

        viewer.log_points(self.path, state.particle_q)
        self._signature = "legacy"
