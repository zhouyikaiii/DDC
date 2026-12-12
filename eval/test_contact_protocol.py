"""Regression tests for the frozen foot--world-plane contact protocol."""
import unittest

import mujoco
import numpy as np

from contact_protocol import (
    FootGroundContactProtocol,
    contact_trace_sha256,
    mj_forward_preserving_integration,
)


class ContactProtocolTest(unittest.TestCase):
    def test_self_contact_is_not_ground_force_and_child_geom_is_counted(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <option timestep="0.001"/>
              <worldbody>
                <geom name="floor" type="plane" size="2 2 .1"/>
                <body name="foot_root" pos="0 0 .045">
                  <freejoint/>
                  <body name="foot_tip">
                    <geom name="foot_geom" type="sphere" size=".05" mass="1"/>
                  </body>
                </body>
                <body name="shin" pos=".075 0 .045">
                  <freejoint/>
                  <geom name="shin_geom" type="sphere" size=".05" mass="1"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        data = mujoco.MjData(model)
        for _ in range(10):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        foot = int(model.body("foot_root").id)
        shin = int(model.body("shin").id)
        protocol = FootGroundContactProtocol(model, (foot,))
        ground_only = protocol.force(data, foot)

        all_foot_contacts = 0.0
        foot_shin = 0.0
        wrench = np.zeros(6)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            mujoco.mj_contactForce(model, data, contact_id, wrench)
            bodies = {
                int(model.geom_bodyid[contact.geom1]),
                int(model.geom_bodyid[contact.geom2]),
            }
            # The actual foot geom is on the descendant body, not the root.
            if int(model.body("foot_tip").id) in bodies:
                all_foot_contacts += max(0.0, float(wrench[0]))
                if shin in bodies:
                    foot_shin += max(0.0, float(wrench[0]))

        description = protocol.describe((foot,))
        self.assertGreater(ground_only, 0.0)
        self.assertGreater(foot_shin, 0.0)
        self.assertAlmostEqual(all_foot_contacts, ground_only + foot_shin, places=10)
        self.assertLess(ground_only, all_foot_contacts)
        self.assertEqual(description["ground_geoms"], [
            {"id": 0, "name": "floor", "body_id": 0, "type": "plane"}
        ])
        self.assertEqual(
            description["integration_state_preservation"],
            "mjSTATE_INTEGRATION_saved_and_restored_around_metric_mj_forward",
        )
        self.assertIn(int(model.body("foot_tip").id), description["feet"][0]["descendant_body_ids"])
        self.assertEqual(description["feet"][0]["geom_names"], ["foot_geom"])

    def test_metric_forward_restores_complete_integration_state(self):
        model = mujoco.MjModel.from_xml_string(
            """<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
            <body name="foot" pos="0 0 .04"><freejoint/>
            <geom name="foot_geom" type="sphere" size=".05" mass="1"/></body>
            </worldbody></mujoco>"""
        )
        data = mujoco.MjData(model)
        for _ in range(3):
            mujoco.mj_step(model, data)
        data.qacc_warmstart[:] = np.linspace(0.125, 0.875, model.nv)
        signature = mujoco.mjtState.mjSTATE_INTEGRATION
        before = np.empty(mujoco.mj_stateSize(model, signature))
        after = np.empty_like(before)
        mujoco.mj_getState(model, data, before, signature)
        mj_forward_preserving_integration(model, data)
        mujoco.mj_getState(model, data, after, signature)
        np.testing.assert_array_equal(before, after)

    def test_trace_hash_is_stable_and_channel_order_sensitive(self):
        left = np.array([0.0, 1.0, 2.0])
        right = np.array([3.0, 4.0, 5.0])
        digest = contact_trace_sha256(left, right)
        self.assertEqual(digest, contact_trace_sha256(left.copy(), right.copy()))
        self.assertNotEqual(digest, contact_trace_sha256(right, left))


if __name__ == "__main__":
    unittest.main(verbosity=2)
