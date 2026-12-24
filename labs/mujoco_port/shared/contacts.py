"""CPU and GPU contact extraction that never trusts stale Warp geom ids."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


def _warp_contact_type() -> Any:
    """Return ``mujoco_warp`` ``ContactType`` from the public or 4.1.0 private module."""
    import mujoco_warp

    contact_type = getattr(getattr(mujoco_warp, "types", None), "ContactType", None)
    if contact_type is None:
        from mujoco_warp._src.types import ContactType as contact_type
    if contact_type is None:
        raise RuntimeError("mujoco_warp ContactType is missing")
    return contact_type


def warp_contact_geoms(mjw_data: Any, world_id: int, ncon: int) -> list[tuple[int, int]]:
    """Read true Warp contact geom pairs, bypassing corrupted host ``geom1/geom2``."""
    nacon = min(int(mjw_data.nacon.numpy()[0]), int(mjw_data.naconmax))
    worldid = np.asarray(mjw_data.contact.worldid.numpy()[:nacon])
    ctype = np.asarray(mjw_data.contact.type.numpy()[:nacon])
    contact_type = _warp_contact_type()
    exported = int(contact_type.CONSTRAINT) | int(contact_type.PASSIVE)
    mask = (worldid == int(world_id)) & ((ctype & exported) != 0)
    geoms = np.asarray(mjw_data.contact.geom.numpy()[:nacon])[mask]
    contact_geoms = [(int(pair[0]), int(pair[1])) for pair in geoms]
    if len(contact_geoms) != int(ncon):
        raise RuntimeError(
            f"Warp contact geom count {len(contact_geoms)} != mj_data.ncon {int(ncon)}"
        )
    return contact_geoms


def extract_contact_wrenches(
    sim: Any,
    geom_a: str,
    geom_b: str,
    world_id: int = 0,
) -> dict[str, Any]:
    """Return contact wrenches for one geom pair on CPU MuJoCo or Newton.

    Names must resolve exactly or by a unique ``name_<index>`` suffix. GPU
    paths sync host ``mj_data`` and replace geom ids with Warp pairs.
    Speculative ``dist > 0`` contacts are ignored.
    """
    from shared.runtime import label_matches, resolve_named_id, sync_sim_world

    mj_model, mj_data, contact_geoms = sync_sim_world(sim, world_id)
    id_a = resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_a)
    id_b = resolve_named_id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_b)
    wanted = {id_a, id_b}
    wrenches: list[np.ndarray] = []
    total = np.zeros(6, dtype=np.float64)
    ncon = int(mj_data.ncon)
    if contact_geoms is not None and len(contact_geoms) != ncon:
        raise RuntimeError(f"contact_geoms length {len(contact_geoms)} != ncon {ncon}")
    for i in range(ncon):
        contact = mj_data.contact[i]
        if float(contact.dist) > 0.0:
            continue
        if contact_geoms is None:
            pair = {int(contact.geom1), int(contact.geom2)}
            g2 = int(contact.geom2)
        else:
            g1, g2 = contact_geoms[i]
            pair = {int(g1), int(g2)}
        if pair != wanted:
            continue
        wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(mj_model, mj_data, i, wrench)
        frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
        force_world_on_geom2 = frame.T @ wrench[:3]
        force_world_on_a = force_world_on_geom2 if g2 == id_a else -force_world_on_geom2
        wrenches.append(force_world_on_a)
        total[:3] += force_world_on_a
    return {
        "ncon_pair": len(wrenches),
        "force_world": total[:3].copy(),
        "fz": float(total[2]),
        "force_n": float(np.linalg.norm(total[:3])),
        "solver_mode": sim.solver_mode,
        "overflow_count": int(sim.overflow_count),
        "geom_ids": (id_a, id_b),
        "label_matches_ok": label_matches(geom_a, geom_a) and label_matches(geom_b, geom_b),
    }
