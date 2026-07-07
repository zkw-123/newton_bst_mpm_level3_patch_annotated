"""Newton rigid-body binding helpers for future live-cutter coupling.

数学角色：当前只做 body_name → body_index 查询。下一阶段应把 Newton body_q/body_qd 转成 BST-MPM collider pose/velocity。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# Binding metadata for future live collider: Newton rigid body -> BST-MPM collider.
@dataclass
class NewtonBodyBinding:
    """Binding from a Newton rigid body to a BST-MPM collider.

    Phase 1 only records the intended body. Phase 2 will update collider buffers
    from Newton state.body_q/body_qd each step.
    """

    body_name: str
    body_index: Optional[int] = None

    @staticmethod
    # Search different possible Newton model name fields across Newton versions.
    def find_body_index(model, body_name: str) -> Optional[int]:
        candidates = []
        for attr in ("body_names", "body_name", "body_key", "body_q" ):
            if hasattr(model, attr):
                candidates.append(attr)

        # Preferred path: model.body_names exists.
        if hasattr(model, "body_names"):
            names = list(getattr(model, "body_names"))
            for i, name in enumerate(names):
                if str(name).endswith(body_name) or str(name) == body_name:
                    return i

        # Some Newton versions expose names through builder metadata or labels.
        # Fallback path for versions exposing body labels instead of body_names.
        if hasattr(model, "body_label"):
            labels = list(getattr(model, "body_label"))
            for i, name in enumerate(labels):
                if str(name).endswith(body_name) or str(name) == body_name:
                    return i

        return None

    # Store body_index once found. Future version will use it to read body_q/body_qd.
    def bind(self, model) -> Optional[int]:
        self.body_index = self.find_body_index(model, self.body_name)
        return self.body_index
