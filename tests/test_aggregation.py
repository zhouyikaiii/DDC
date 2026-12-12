"""Report invariants: exact membership, provenance and pooled counts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import aggregate_results as A


def record(method, mid, outcome="perfect"):
    schema=json.loads((ROOT/"eval/metric_schema.json").read_text())
    defaults={"int":0,"float":0.0,"bool":False,"str":"","list":[]}
    metrics={key:copy.deepcopy(defaults[kind]) for key,kind in schema.items()}
    metrics.update(motion_id=mid, seed=0, support_foot="L", T=249, single_window=[10,240],
                   success=outcome=="perfect", success_sustained=outcome=="perfect",
                   fell=outcome=="failure", swing_touched=outcome in ("both","touch"),
                   hop_count=int(outcome=="both"))
    metrics["contact_protocol"]={"version":"foot_world_plane_normal_force_v1",
        "sample_phase":"post_policy_inference_pre_actuation_live_mjdata_after_mj_forward",
        "instrumentation_state_restore":"mjSTATE_INTEGRATION_saved_and_restored",
        "integration_state_preservation":"mjSTATE_INTEGRATION_saved_and_restored_around_metric_mj_forward",
        "excluded_contacts":["foot-foot","foot-shin","foot-other_non_ground"]}
    metrics["contact_trace_sha256"]="d"*64
    row=A.read_manifest()[mid]
    return {"schema_version":1,"identity":{"method":method,"protocol":"benchmark-v1","condition":"clean",
        "split":"test","motion_id":mid,"class":row["class"],"evaluation_seed":0,
        "checkpoint_sha256":"a"*64,"code_sha256":"b"*64,"manifest_sha256":A.MANIFEST_SHA256,
        "metric_sha256":A.sha256(ROOT/"eval/metrics.py"),
        "contact_protocol_sha256":A.sha256(ROOT/"eval/contact_protocol.py"),
        "data_sha256":A.read_checksums()[f"test/sample_{mid}_mj.npz"]},"metrics":metrics}


class AggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids=sorted(mid for mid,row in A.read_manifest().items() if row["split"]=="test")

    def validate(self, records, partial=False):
        return A.validate_records(records,protocol="benchmark-v1",split="test",condition="clean",
                                  seeds=[0],allow_partial=partial)

    def test_duplicate_missing_and_cross_split_rejected(self):
        records=[record("ddc",mid) for mid in self.ids]
        self.validate(records)
        for bad in (records[:-1], records+[records[0]]):
            with self.assertRaises(ValueError):self.validate(bad)
        records[0]["identity"]["split"]="val"
        with self.assertRaises(ValueError):self.validate(records)

    def test_wrong_class_hash_and_mixed_runtime_rejected(self):
        original=[record("ddc",mid) for mid in self.ids]
        for key,value in (("class","P9S9"),("data_sha256","e"*64),("protocol","ablation-v1"),
                          ("checkpoint_sha256","f"*64),("runtime_sha256","c"*64),
                          ("metric_sha256","a"*64),("contact_protocol_sha256","a"*64)):
            records=copy.deepcopy(original);records[0]["identity"][key]=value
            with self.assertRaises(ValueError):self.validate(records)

    def test_nan_and_averaged_booleans_rejected(self):
        for key,value in (("track_Epos",float("nan")),("success",0.5)):
            r=record("ddc",self.ids[0]);r["metrics"][key]=value
            with self.assertRaises(ValueError):self.validate([r],partial=True)

    def test_result_directory_metadata_is_not_a_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"raw").mkdir()
            raw=record("ddc",self.ids[0])
            (root/"raw/one.json").write_text(json.dumps(raw))
            for name in ("run.json", "summary.json", "completion.json"):
                (root/name).write_text(json.dumps({"identity":{"method":"ddc"}}))
            rows, paths=A.load_raw_inputs([root])
            self.assertEqual(rows,[raw]);self.assertEqual(len(paths),1)
            (root/"raw/broken.json").write_text('{}')
            with self.assertRaises(ValueError): A.load_raw_inputs([root])

    def test_all_tables_share_records_and_both_is_pooled(self):
        rows=[]
        for index,method in enumerate(A.METHODS):
            for j,mid in enumerate(self.ids):
                outcome="perfect"
                if index:
                    if j<index:outcome="both"
                    elif j==index:outcome="touch"
                    elif j==89:outcome="failure"
                rows.append(record(method,mid,outcome))
        groups=self.validate(rows)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            A.generate(groups,out,protocol="benchmark-v1",split="test",condition="clean",seeds=[0],partial=False,inputs=[])
            both=A.load_json(out/"pooled_both.json");fig=A.load_json(out/"figure3.json")
            self.assertEqual((both["numerator"],both["denominator"]),(36,44))
            self.assertAlmostEqual(both["percent"],100*36/44)
            self.assertEqual(sum(map(sum,fig["failure_counts"])),8)
            self.assertEqual(fig["baseline_failure_total"],8)
            self.assertTrue(all(n==80 for row in fig["rollout_counts"] for n in row))


if __name__=="__main__":unittest.main()
