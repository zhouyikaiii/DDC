"""Frozen foot--ground contact protocol used by every benchmark harness.

Only contacts between a geom attached to the requested foot body (or one of
its descendants) and a plane geom attached directly to the MuJoCo world body
are counted.  In particular, foot--foot, foot--shin, and other self contacts
can never contribute to the reported normal ground-reaction force.

The caller is responsible for sampling at a documented control boundary.  A
``mj_forward`` must have been performed on that *same live* ``MjData`` before
calling :meth:`FootGroundContactProtocol.force`; native loggers in this frozen
snapshot enforce that ordering themselves.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import mujoco
import numpy as np


PROTOCOL_VERSION = "foot_world_plane_normal_force_v1"
SAMPLE_PHASE = "post_policy_inference_pre_actuation_live_mjdata_after_mj_forward"
INSTRUMENTATION_STATE_RESTORE = "mjSTATE_INTEGRATION_saved_and_restored"
INTEGRATION_STATE_PRESERVATION = "mjSTATE_INTEGRATION_saved_and_restored_around_metric_mj_forward"


def mj_forward_preserving_integration(model, data) -> None:
    """Run ``mj_forward`` on live data without perturbing the subsequent rollout.

    MuJoCo's forward pass updates solver warm-start/integration fields.  Metric-only forward calls must
    not leak those changes into the next official physics step, so save and restore the complete
    ``mjSTATE_INTEGRATION`` state.  Derived/contact arrays produced by ``mj_forward`` remain available
    for immediate metric reads because qpos/qvel are restored to the identical values.
    """
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, signature), dtype=np.float64)
    mujoco.mj_getState(model, data, state, signature)
    try:
        mujoco.mj_forward(model, data)
    finally:
        mujoco.mj_setState(model, data, state, signature)


def _name(model, obj_type, obj_id: int, prefix: str) -> str:
    value = mujoco.mj_id2name(model, obj_type, int(obj_id))
    return value if value is not None else f"<unnamed_{prefix}_{int(obj_id)}>"


def descendant_body_ids(model, root_body_id: int) -> frozenset[int]:
    """Return ``root_body_id`` and every descendant body in the kinematic tree."""
    root = int(root_body_id)
    if root <= 0 or root >= model.nbody:
        raise ValueError(f"foot root must be a non-world body id, got {root}")
    out: set[int] = set()
    for body_id in range(1, model.nbody):
        cursor = body_id
        while cursor != 0:
            if cursor == root:
                out.add(body_id)
                break
            cursor = int(model.body_parentid[cursor])
    return frozenset(out)


def world_plane_geom_ids(model) -> tuple[int, ...]:
    """All plane geoms owned by the world body, in stable geom-id order."""
    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    return tuple(
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == 0 and int(model.geom_type[geom_id]) == plane
    )


class FootGroundContactProtocol:
    """Precomputed geom sets plus force extraction for one MuJoCo model."""

    def __init__(self, model, foot_root_body_ids: Iterable[int] = ()):
        self.model = model
        self.ground_geom_ids = world_plane_geom_ids(model)
        if not self.ground_geom_ids:
            raise ValueError("contact protocol requires at least one world-body plane geom")
        self._ground = frozenset(self.ground_geom_ids)
        self._foot_bodies: dict[int, frozenset[int]] = {}
        self._foot_geoms: dict[int, frozenset[int]] = {}
        for root in foot_root_body_ids:
            self.register_foot(int(root))

    def register_foot(self, root_body_id: int) -> None:
        root = int(root_body_id)
        if root in self._foot_geoms:
            return
        bodies = descendant_body_ids(self.model, root)
        geoms = frozenset(
            geom_id
            for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in bodies
        )
        if not geoms:
            root_name = _name(self.model, mujoco.mjtObj.mjOBJ_BODY, root, "body")
            raise ValueError(f"foot root {root_name!r} (id={root}) has no attached descendant geoms")
        self._foot_bodies[root] = bodies
        self._foot_geoms[root] = geoms

    def force(self, data, foot_root_body_id: int) -> float:
        """Sum nonnegative normal force for foot-descendant--world-plane contacts only."""
        root = int(foot_root_body_id)
        self.register_foot(root)
        foot = self._foot_geoms[root]
        wrench = np.zeros(6, dtype=np.float64)
        total = 0.0
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            is_foot_ground = (
                (geom1 in foot and geom2 in self._ground)
                or (geom2 in foot and geom1 in self._ground)
            )
            if not is_foot_ground:
                continue
            wrench.fill(0.0)
            mujoco.mj_contactForce(self.model, data, contact_id, wrench)
            total += max(0.0, float(wrench[0]))
        return total

    def describe(self, foot_root_body_ids: Iterable[int] = ()) -> dict:
        roots = tuple(int(x) for x in foot_root_body_ids)
        for root in roots:
            self.register_foot(root)
        return {
            "version": PROTOCOL_VERSION,
            "sample_phase": SAMPLE_PHASE,
            "instrumentation_state_restore": INSTRUMENTATION_STATE_RESTORE,
            "integration_state_preservation": INTEGRATION_STATE_PRESERVATION,
            "force_component": "MuJoCo contact-frame normal force[0], clipped at zero",
            "ground_geoms": [
                {
                    "id": int(geom_id),
                    "name": _name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id, "geom"),
                    "body_id": int(self.model.geom_bodyid[geom_id]),
                    "type": "plane",
                }
                for geom_id in self.ground_geom_ids
            ],
            "feet": [
                {
                    "root_body_id": root,
                    "root_body_name": _name(
                        self.model, mujoco.mjtObj.mjOBJ_BODY, root, "body"
                    ),
                    "descendant_body_ids": sorted(self._foot_bodies[root]),
                    "geom_ids": sorted(self._foot_geoms[root]),
                    "geom_names": [
                        _name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id, "geom")
                        for geom_id in sorted(self._foot_geoms[root])
                    ],
                }
                for root in roots
            ],
            "excluded_contacts": ["foot-foot", "foot-shin", "foot-other_non_ground"],
        }


_CACHE: dict[int, tuple[object, FootGroundContactProtocol]] = {}


def protocol_for(model, foot_root_body_ids: Iterable[int] = ()) -> FootGroundContactProtocol:
    """Return a process-local protocol cache keyed by model identity."""
    key = id(model)
    cached = _CACHE.get(key)
    if cached is None or cached[0] is not model:
        protocol = FootGroundContactProtocol(model, foot_root_body_ids)
        _CACHE[key] = (model, protocol)
    else:
        protocol = cached[1]
        for root in foot_root_body_ids:
            protocol.register_foot(int(root))
    return protocol


def foot_ground_fz(model, data, foot_root_body_id: int) -> float:
    return protocol_for(model, (foot_root_body_id,)).force(data, foot_root_body_id)


def describe_contact_protocol(model, foot_root_body_ids: Iterable[int]) -> dict:
    roots = tuple(int(x) for x in foot_root_body_ids)
    return protocol_for(model, roots).describe(roots)


def contact_trace_sha256(fz_l, fz_r) -> str:
    """Stable hash of the exact two-channel force trace consumed by metrics.py."""
    trace = np.column_stack((np.asarray(fz_l, dtype="<f8"), np.asarray(fz_r, dtype="<f8")))
    return hashlib.sha256(np.ascontiguousarray(trace).tobytes()).hexdigest()
