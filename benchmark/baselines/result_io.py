"""Persist complete metric records from native Python 3.8+ adapter processes."""
import datetime
import json
import math
import os
from pathlib import Path


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite metric value")
    return value


def capture_metrics(motion_id, metrics):
    """Write one completed rollout immediately; never average across motions or seeds."""
    request_path = os.environ.get("DDC_BASELINE_REQUEST")
    if not request_path:
        return
    request = json.loads(Path(request_path).read_text())
    identity = request["identities"][motion_id]
    metrics = _plain(metrics)
    for key in ("success", "fell", "swing_touched"):
        if type(metrics.get(key)) is not bool:
            raise ValueError("Metric {} must be a boolean".format(key))
    record = {
        "schema_version": 1,
        "identity": identity,
        "metrics": metrics,
        "runtime": request["runtime"],
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    path = Path(request["raw_dir"]) / (motion_id + "__seed0.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(str(temporary), str(path))
