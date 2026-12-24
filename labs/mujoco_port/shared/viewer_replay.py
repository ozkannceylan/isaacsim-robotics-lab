"""ViewerGL helpers for Lab 3/4 MP4 replay."""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a Warp array or sequence to NumPy."""
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def world0_body_index(model: Any, body_q: np.ndarray) -> int:
    """Return the world-0 body index ViewerGL should treat as the robot base.

    Newton 1.9 stores ``body_world_start`` as an exclusive end. For one world
    that value equals ``body_count``, which is out of range for ``body_q``.
    An in-range ``starts[0]`` is kept so older layouts still work.
    """
    n_bodies = int(body_q.shape[0])
    starts_attr = getattr(model, "body_world_start", None)
    if starts_attr is None:
        return 0
    starts = np.asarray(_as_numpy(starts_attr), dtype=np.int32).reshape(-1)
    if starts.size == 0:
        return 0
    start = int(starts[0])
    if 0 <= start < n_bodies:
        return start
    return 0


def rendered_origin(model: Any, state: Any, viewer: Any) -> np.ndarray:
    """Return the robot base where ViewerGL draws it: ``body_q + world_offsets``."""
    body_q = np.asarray(_as_numpy(state.body_q), dtype=np.float64)
    origin = body_q[world0_body_index(model, body_q), :3].copy()
    offsets = getattr(viewer, "world_offsets", None)
    if offsets is None:
        return origin
    visual = np.asarray(_as_numpy(offsets), dtype=np.float64)
    if visual.ndim == 2 and visual.shape[0] >= 1:
        origin = origin + visual[0, :3]
    return origin


def _shape_leaf(label: str | None) -> str:
    """Return the last path segment of a Newton shape label."""
    if not label:
        return ""
    return str(label).split("/")[-1]


def is_visual_shape(label: str | None) -> bool:
    """Return True for Menagerie / Newton visual meshes."""
    return _shape_leaf(label).endswith("_visual")


def is_static_scene_shape(label: str | None) -> bool:
    """Return True for unclassed table, floor, or Lab 4 obstacle geoms."""
    if not label:
        return False
    text = str(label)
    leaf = _shape_leaf(text)
    token = re.sub(r"_\d+$", "", leaf)
    if leaf.endswith("_visual") or token.endswith("_visual"):
        return False
    if "/table/" in text or leaf.startswith("table_") or token.startswith("table_"):
        return True
    if "/floor" in text or leaf == "floor" or leaf.startswith("floor") or token == "floor":
        return True
    if "/box_" in text or leaf.startswith("box_") or token.startswith("box_"):
        return True
    if token in {"box", "box_geom", "grasp_box", "target_pad", "target_geom", "target_zone"}:
        return True
    if "/box/" in text or "/grasp_box/" in text or "/target_pad/" in text:
        return True
    return False


def show_scene_shapes(model: Any) -> None:
    """Show visual meshes and unclassed scene geoms. Keep robot colliders hidden.

    Newton 1.9 ``shape_label`` distinguishes ``*_visual`` meshes, robot
    collision geoms, and unclassed table / floor / box geoms. If labels are
    missing, this function leaves ``shape_flags`` unchanged.
    """
    import newton

    labels = getattr(model, "shape_label", None)
    flags_attr = getattr(model, "shape_flags", None)
    if labels is None or flags_attr is None:
        return
    labels = list(labels)
    flags = np.asarray(_as_numpy(flags_attr), dtype=np.int32).copy()
    if len(labels) != int(flags.shape[0]):
        return
    visible = int(newton.ShapeFlags.VISIBLE)
    for index, label in enumerate(labels):
        if is_visual_shape(label) or is_static_scene_shape(label):
            flags[index] |= visible
    flags_attr.assign(flags)
