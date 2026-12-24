"""Windows-safe analytical kinematics and dynamics on ``mujoco==4.1.0`` CPU."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


class AnalyticalModel:
    """MuJoCo CPU analytical engine used in place of Pinocchio / coal / TOPP-RA."""

    def __init__(self, mj_model: mujoco.MjModel, robot_root_body_id: int = 1) -> None:
        if int(robot_root_body_id) <= 0:
            raise ValueError("robot_root_body_id must not be the world body 0")
        self.model = mj_model
        self.robot_root_body_id = int(robot_root_body_id)
        self.data = mujoco.MjData(mj_model)

    def _set_state(self, q: np.ndarray, v: np.ndarray | None = None) -> None:
        """Write ``q`` / ``v`` onto the scratch data."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.model.nq)
        self.data.qpos[:] = q_arr
        if v is None:
            self.data.qvel[:] = 0.0
        else:
            self.data.qvel[:] = np.asarray(v, dtype=np.float64).reshape(self.model.nv)

    def fk_site(self, q: np.ndarray, site_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return site position ``(3,)`` and rotation ``(3, 3)``."""
        self._set_state(q)
        mujoco.mj_kinematics(self.model, self.data)
        site_id = self._named_id(mujoco.mjtObj.mjOBJ_SITE, site_name)
        pos = self.data.site_xpos[site_id].copy()
        rot = self.data.site_xmat[site_id].reshape(3, 3).copy()
        return pos, rot

    def fk_body(self, q: np.ndarray, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return body position ``(3,)`` and rotation ``(3, 3)``."""
        self._set_state(q)
        mujoco.mj_kinematics(self.model, self.data)
        body_id = self._named_id(mujoco.mjtObj.mjOBJ_BODY, body_name)
        pos = self.data.xpos[body_id].copy()
        rot = self.data.xmat[body_id].reshape(3, 3).copy()
        return pos, rot

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Dense mass matrix from ``mj_fullM`` (``data.qM`` is absent in 4.1.0)."""
        self._set_state(q)
        mujoco.mj_forward(self.model, self.data)
        dst = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, self.data, dst)
        return dst

    def bias_forces(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Coriolis + centrifugal + gravity via ``mj_rne(..., flg_acc=0)``."""
        self._set_state(q, v)
        mujoco.mj_forward(self.model, self.data)
        out = np.zeros(self.model.nv, dtype=np.float64)
        mujoco.mj_rne(self.model, self.data, 0, out)
        return out

    def inverse_dynamics(self, q: np.ndarray, v: np.ndarray, qacc: np.ndarray) -> np.ndarray:
        """``M(q) @ qacc + bias(q, v)``, including ``dof_armature * qacc``."""
        acc = np.asarray(qacc, dtype=np.float64).reshape(self.model.nv)
        return self.mass_matrix(q) @ acc + self.bias_forces(q, v)

    def site_jacobian(self, q: np.ndarray, site_name: str) -> np.ndarray:
        """Site Jacobian ``(6, nv)`` ordered ``[lin; ang]``."""
        self._set_state(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        site_id = self._named_id(mujoco.mjtObj.mjOBJ_SITE, site_name)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
        return np.vstack([jacp, jacr])

    def site_jacobian_dot_qvel(self, q: np.ndarray, v: np.ndarray, site_name: str) -> np.ndarray:
        """Return ``J_dot @ qvel`` as ``[lin; ang]``.

        Uses ``mj_forward`` + ``qacc = 0`` + ``mj_rnePostConstraint``, then
        reorders ``[ang; lin]`` to ``[lin; ang]`` and adds ``model.opt.gravity``.
        """
        self._set_state(q, v)
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(self.model, self.data)
        site_id = self._named_id(mujoco.mjtObj.mjOBJ_SITE, site_name)
        acc = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectAcceleration(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, acc, 0)
        # mj_objectAcceleration is [ang; lin]. After mj_rnePostConstraint the
        # linear term includes -gravity, so restore classical J_dot @ v by
        # adding model.opt.gravity. Do not add gravity on a kinematics-only path.
        linear = acc[3:] + np.asarray(self.model.opt.gravity, dtype=np.float64)
        return np.concatenate([linear, acc[:3]])

    def com_position(self, q: np.ndarray) -> np.ndarray:
        """Subtree CoM of ``robot_root_body_id`` (never world body 0)."""
        self._set_state(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.subtree_com[self.robot_root_body_id].copy()

    def com_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Subtree CoM Jacobian ``(3, nv)`` for ``robot_root_body_id``."""
        self._set_state(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac, self.robot_root_body_id)
        return jac

    def kinetic_energy(self, q: np.ndarray, v: np.ndarray) -> float:
        """Kinetic energy from ``mj_energyVel`` after enabling energy computation."""
        self._set_state(q, v)
        self.model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_energyVel(self.model, self.data)
        return float(self.data.energy[1])

    def check_collision(self, q: np.ndarray) -> tuple[int, list[tuple[str, str]]]:
        """Run ``mj_fwdPosition`` + ``mj_collision`` and return geom-name pairs.

        Parent-child pairs stay filtered by MuJoCo. Speculative ``dist > 0``
        contacts are ignored. Mechanically adjacent pairs are not expanded.
        """
        self._set_state(q)
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        pairs: list[tuple[str, str]] = []
        for i in range(int(self.data.ncon)):
            contact = self.data.contact[i]
            if float(contact.dist) > 0.0:
                continue
            g1 = int(contact.geom1)
            g2 = int(contact.geom2)
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom_{g1}"
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom_{g2}"
            pairs.append((n1, n2))
        return len(pairs), pairs

    def _named_id(self, obj_type: Any, name: str) -> int:
        """Exact name lookup; missing names raise."""
        obj_id = int(mujoco.mj_name2id(self.model, obj_type, name))
        if obj_id < 0:
            raise RuntimeError(f"MuJoCo object {name!r} was not found")
        return obj_id
