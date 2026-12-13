"""Disabled legacy post-processor.

It created a fresh ``MjData`` and reconstructed contacts from recorded qpos/qvel.  That makes the
touchdown/hop force trace come from a different solver state and timing than the actual rollout.
The OmniXtreme and Humanoid-GPT adapters feed their live control-boundary ``MjData`` to
``fulllog_native.log_step``. This module rejects calls to the obsolete reconstruction path.
"""

def compute(qpos_traj, qvel_traj, fz_traj, model, mid, nom_h, HZ):
    raise RuntimeError(
        "fullmetrics_post.compute is forbidden by the frozen contact protocol; "
        "capture the live rollout MjData with fulllog_native.log_step"
    )
