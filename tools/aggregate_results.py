#!/usr/bin/env python3
"""Validate per-rollout results and generate all tables from the same records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

from data_manifest import CLASSES, MANIFEST_SHA256, METADATA, read_checksums, read_manifest, sha256
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from protocol_io import validate_raw

METHODS = {"ddc": "DDC", "protomotions": "ProtoMotions", "mosaic": "MOSAIC", "sonic": "SONIC",
           "twist": "TWIST", "gmt": "GMT", "omnixtreme": "OmniXtreme",
           "humanoid_gpt": "Humanoid-GPT Transformer", "holomotion": "HoloMotion"}
BALANCE = ("xcom_margin_ml_min", "xcom_margin_ap_min", "com_margin_ml_min", "com_margin_ap_min",
           "xcom_margin_viol_dur", "track_Epos", "track_Evel", "track_Eacc", "slippage_mm_s",
           "dof_vel_jerk_rms", "time_to_fall", "hop_count")
BOOLS = ("success", "fell", "swing_touched", "track_fail")


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key: {k}")
        result[k] = v
    return result


def load_json(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON number in {path}: {value}")
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object, parse_constant=reject)


def load_raw_inputs(paths):
    records, inputs = [], []
    for source in paths:
        source = Path(source)
        if not source.exists():
            raise ValueError(f"Input does not exist: {source}")
        candidates = sorted(source.rglob("*.json")) if source.is_dir() else [source]
        for path in candidates:
            value = load_json(path)
            identity = value.get("identity", {}) if isinstance(value, dict) else {}
            # run/summary/completion JSON also have identities, but are not rollouts.
            is_raw = (path.parent.name == "raw" or not source.is_dir() or
                      (isinstance(identity, dict) and "motion_id" in identity))
            if is_raw:
                if not isinstance(value, dict) or "identity" not in value or "metrics" not in value:
                    raise ValueError(f"Malformed per-rollout file: {path}")
                records.append(value)
                inputs.append(path)
    return records, inputs


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite metric")
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


def classify(metrics):
    p, f = metrics["success"], metrics["fell"]
    if p and f:
        raise ValueError("A rollout cannot be both Perfect and Failure")
    marginal = not p and not f
    touch, hop = metrics["swing_touched"], metrics["hop_count"] > 0
    sustained = not f and not touch and not hop
    if p != (sustained and not metrics["track_fail"]):
        raise ValueError("Outcome booleans disagree with sustained stance/tracking")
    return {"Perfect": p, "Marginal": marginal, "Failure": f,
            "recovery": marginal and not sustained, "drift": marginal and sustained,
            "touchdown": marginal and touch, "hop": marginal and hop,
            "both": marginal and touch and hop, "touchdown_only": marginal and touch and not hop,
            "hop_only": marginal and hop and not touch, "other_marginal": marginal and not touch and not hop}


def validate_records(records, *, protocol, split, condition, seeds, methods=None, allow_partial=False):
    manifest, checksums = read_manifest(), read_checksums()
    kernels = load_json(Path(__file__).resolve().parents[1] / "eval/protocols.json")[protocol]["files"]
    metric_path = "eval/metrics.py" if protocol == "benchmark-v1" else "eval/protocols/ablation_v1/metrics.py"
    expected = {mid for mid, row in manifest.items() if row["split"] == split}
    groups, seen, stable = defaultdict(list), set(), {}
    for record in records:
        validate_raw(record)
        if record.get("schema_version") != 1 or not isinstance(record.get("metrics"), dict):
            raise ValueError("Unsupported per-rollout record schema")
        ident, metrics = record["identity"], record["metrics"]
        finite(record)
        method, mid, seed = ident["method"], ident["motion_id"], ident["evaluation_seed"]
        if method not in METHODS or (methods is not None and method not in methods):
            raise ValueError(f"Unexpected method: {method}")
        if (ident["protocol"], ident["split"], ident["condition"]) != (protocol, split, condition):
            raise ValueError("Input records mix protocols, splits or conditions")
        if ident.get("metric_sha256") != kernels[metric_path]:
            raise ValueError("Metric implementation does not match the named protocol")
        if protocol == "benchmark-v1" and ident.get("contact_protocol_sha256") != kernels["eval/contact_protocol.py"]:
            raise ValueError("Contact implementation does not match benchmark-v1")
        if mid not in expected or ident["class"] != manifest[mid]["class"]:
            raise ValueError(f"Motion/class does not match the fixed split: {mid}")
        if type(seed) is not int or seed not in seeds:
            raise ValueError(f"Unexpected evaluation seed: {seed}")
        if ident["manifest_sha256"] != MANIFEST_SHA256:
            raise ValueError("Raw record uses a different data manifest")
        if ident["data_sha256"] != checksums[f"{split}/sample_{mid}_mj.npz"]:
            raise ValueError(f"Raw record uses different motion bytes: {mid}")
        for key in ("checkpoint_sha256", "code_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", ident.get(key, "")):
                raise ValueError(f"Missing/invalid provenance field: {key}")
        signature = json.dumps({k:v for k,v in ident.items() if k not in
            ("motion_id", "class", "evaluation_seed", "data_sha256")}, sort_keys=True)
        if method in stable and stable[method] != signature:
            raise ValueError(f"Mixed checkpoints or code versions within {method}")
        stable[method] = signature
        key = (method, mid, seed)
        if key in seen:
            raise ValueError(f"Duplicate rollout: {key}")
        seen.add(key)
        for key in BOOLS:
            if type(metrics.get(key)) is not bool:
                raise ValueError(f"Missing or non-boolean metric {key}; per-seed raw is required")
        for key in BALANCE:
            if type(metrics.get(key)) not in (int, float) or not math.isfinite(metrics[key]):
                raise ValueError(f"Missing/non-finite continuous metric: {key}")
        if type(metrics["hop_count"]) is not int or metrics["hop_count"] < 0:
            raise ValueError("hop_count must be a nonnegative integer")
        if metrics.get("motion_id", mid) != mid or metrics.get("seed", seed) != seed:
            raise ValueError("Metric identity disagrees with rollout identity")
        classify(metrics)
        groups[method].append(record)
    if not groups:
        raise ValueError("No per-rollout results found")
    if methods is not None and set(groups) != set(methods):
        raise ValueError(f"Missing methods: {sorted(set(methods)-set(groups))}")
    for method, group in groups.items():
        observed = {(r["identity"]["motion_id"], r["identity"]["evaluation_seed"]) for r in group}
        if not allow_partial and observed != {(mid, seed) for mid in expected for seed in seeds}:
            raise ValueError(f"{method} does not contain the complete {split} split for every requested seed")
    return groups


def summarize(records):
    metrics = [r["metrics"] for r in records]
    numeric_keys = {k for k, value in metrics[0].items() if type(value) in (int, float, bool)
                    and k not in ("seed", "T")}
    for metric in metrics:
        current = {k for k, value in metric.items() if type(value) in (int, float, bool) and k not in ("seed", "T")}
        if current != numeric_keys:
            raise ValueError("Metric schema changes within one result group")
    counts = {key: sum(classify(m)[key] for m in metrics) for key in classify(metrics[0])}
    n = len(metrics)
    if sum(counts[k] for k in ("Perfect", "Marginal", "Failure")) != n:
        raise ValueError("P+M+F count mismatch")
    return {"N": n, "counts": counts, "rates_percent": {k: 100*v/n for k,v in counts.items()},
            "metric_means": {k: statistics.fmean(float(m[k]) for m in metrics) for k in sorted(numeric_keys)}}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    headers = list(rows[0])
    def text(value):
        return f"{value:.8g}" if isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(text(row[k]) for k in headers) + " |" for row in rows]
    path.with_suffix(".md").write_text("\n".join(lines)+"\n")


def generate(groups, out, *, protocol, split, condition, seeds, partial, inputs):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    benchmark_complete = (not partial and protocol=="benchmark-v1" and split=="test"
                          and condition=="clean" and seeds==[0] and set(groups)==set(METHODS))
    for name in ("figure3.json","pooled_both.json"):
        if not benchmark_complete and (out/name).exists():
            raise ValueError("Output directory contains previous full-benchmark files; use a fresh directory")
    summaries, table2, table_a4, class_rows, seed_rows = {}, [], [], [], []
    for method in METHODS:
        if method not in groups:
            continue
        records = groups[method]; summary = summarize(records); summaries[method] = summary
        c, rates, means = summary["counts"], summary["rates_percent"], summary["metric_means"]
        table2.append({"method": METHODS[method], "N": summary["N"],
                       **{k: c[k] for k in ("Perfect", "Marginal", "Failure")},
                       **{k+"_percent": rates[k] for k in ("Perfect", "Marginal", "Failure")},
                       **{k: means[k] for k in ("xcom_margin_ml_min", "xcom_margin_ap_min", "xcom_margin_viol_dur")}})
        table_a4.append({"method": METHODS[method], "N": summary["N"], **{k: means[k] for k in BALANCE},
                         "track_fail_count": sum(r["metrics"]["track_fail"] for r in records)})
        for label in CLASSES:
            selected = [r for r in records if r["identity"]["class"] == label]
            if selected:
                a = summarize(selected)
                class_rows.append({"method": method, "class": label, "N": a["N"], **a["counts"], **a["metric_means"]})
        for seed in seeds:
            selected = [r for r in records if r["identity"]["evaluation_seed"] == seed]
            if selected:
                a = summarize(selected)
                seed_rows.append({"method": method, "evaluation_seed": seed, "N": a["N"], **a["counts"], **a["metric_means"]})
    # Continuous columns common to both tables originate from exactly the same records.
    for x,y in zip(table2,table_a4):
        for key in ("xcom_margin_ml_min", "xcom_margin_ap_min", "xcom_margin_viol_dur"):
            if x[key] != y[key]:
                raise ValueError("Table 2 / Table A4 disagreement")
    write_table(out/"table2.csv",table2); write_table(out/"table_a4.csv",table_a4)
    # Numeric schemas may contain optional metrics in different native harnesses.
    for filename, rows in (("per_class.csv",class_rows),("per_seed.csv",seed_rows)):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        write_table(out/filename,[{k:row.get(k,"") for k in keys} for row in rows])
    write_json(out/"summary.json", {"protocol":protocol,"split":split,"condition":condition,
                                    "evaluation_seeds":seeds,"partial":partial,"methods":summaries})
    if benchmark_complete:
        baseline = [r for method,group in groups.items() if method!="ddc" for r in group]
        failures = [[0]*3 for _ in range(3)]; totals = [[0]*3 for _ in range(3)]
        for record in baseline:
            label=record["identity"]["class"]; p,s=int(label[1]),int(label[3])
            totals[p][s]+=1; failures[p][s]+=int(record["metrics"]["fell"])
        failure_total=sum(summaries[m]["counts"]["Failure"] for m in groups if m!="ddc")
        if sum(map(sum,failures))!=failure_total:
            raise ValueError("Figure 3 / Table 2 Failure total mismatch")
        both=sum(classify(r["metrics"])["both"] for r in baseline)
        marginal=sum(classify(r["metrics"])["Marginal"] for r in baseline)
        write_json(out/"figure3.json",{"failure_counts":failures,"rollout_counts":totals,
            "failure_percent":[[100*failures[p][s]/totals[p][s] for s in range(3)] for p in range(3)],
            "baseline_failure_total":failure_total})
        write_json(out/"pooled_both.json",{"numerator":both,"denominator":marginal,
            "percent":100*both/marginal if marginal else None,"pooling":"All baseline policy-motion rollouts"})
    report=["# Evaluation results",f"Protocol: `{protocol}`. Split: `{split}`. Condition: `{condition}`.",
            f"Evaluation seeds: {seeds}. Completeness: {'partial smoke run' if partial else 'complete requested splits'}.",
            (out/"table2.md").read_text(),"All counts and continuous metrics are derived from the same per-rollout JSON files."]
    if benchmark_complete:
        report += [f"Pooled baseline both: {both}/{marginal}" + (f" = {100*both/marginal:.8f}%." if marginal else " (undefined percentage)."),
                   f"Figure 3 Failure total equals the baseline Table 2 total: {failure_total}."]
    (out/"REPORT.md").write_text("\n\n".join(report)+"\n")
    write_json(out/"provenance.json",{"input_sha256":{str(p):sha256(p) for p in inputs},
        "manifest_sha256":MANIFEST_SHA256,"aggregation_script_sha256":sha256(Path(__file__)),
        "rollouts":sum(len(x) for x in groups.values()),"complete_nine_method_benchmark":benchmark_complete})
    return {"methods":len(groups),"rollouts":sum(len(x) for x in groups.values()),"complete_benchmark":benchmark_complete}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,action="append",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--protocol",choices=("benchmark-v1","ablation-v1"),default="benchmark-v1")
    parser.add_argument("--split",choices=("val","test"),default="test")
    parser.add_argument("--condition",choices=("clean","noisy"),default="clean")
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--methods",help="Comma-separated method identifiers; require every listed method")
    parser.add_argument("--allow-partial",action="store_true",help="Smoke results only; disables full Figure 3/both export")
    args=parser.parse_args()
    try:
        seeds=args.seeds if args.seeds is not None else ([0] if args.condition=="clean" else list(range(10)))
        if not seeds or len(set(seeds))!=len(seeds) or any(s<0 for s in seeds):
            raise ValueError("Seeds must be distinct nonnegative integers")
        methods=args.methods.split(",") if args.methods else None
        records,inputs=load_raw_inputs(args.input)
        groups=validate_records(records,protocol=args.protocol,split=args.split,condition=args.condition,
                                seeds=seeds,methods=methods,allow_partial=args.allow_partial)
        print(json.dumps(generate(groups,args.out,protocol=args.protocol,split=args.split,condition=args.condition,
                                  seeds=seeds,partial=args.allow_partial,inputs=inputs)))
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f"Aggregation failed: {exc}",file=sys.stderr);return 1


if __name__=="__main__":
    raise SystemExit(main())
