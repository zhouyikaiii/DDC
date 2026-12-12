"""Disabled legacy post-processor.

It created a fresh ``MjData`` and reconstructed contacts from recorded qpos/qvel.  That makes the
touchdown/hop force trace come from a different solver state and timing than the actual rollout.
The frozen OmniXtreme and Humanoid-GPT adapters now feed their live control-boundary ``MjData`` to
``fulllog_native.log_step``; this module remains only to make accidental old-protocol use fail loudly.
"""

def compute(qpos_traj, qvel_traj, fz_traj, model, mid, nom_h, HZ):
    raise RuntimeError(
        "fullmetrics_post.compute is forbidden by the frozen contact protocol; "
        "capture the live rollout MjData with fulllog_native.log_step"
    )
