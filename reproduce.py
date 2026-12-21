"""Independent analysis of SilentFail-Bench's public observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fetch import DATA, REVISION, ROOT, prepare
from metrics import auc, endpoint, judge_increments, panel

V = DATA / "swebench_pilot50"
M = DATA / "replication_multilingual"
D = DATA / "agent_axis_deepseek"


def records(path):
    with path.open() as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def gold(run):
    report = json.loads((DATA / "gold_modal" / run / "report.json").read_text())
    labels = {}
    for field, value in [
        ("resolved_ids", 1),
        ("unresolved_ids", 0),
        ("error_ids", None),
    ]:
        for key in report[field]:
            if key in labels:
                raise ValueError(f"Duplicate outcome in {run}")
            labels[key] = value
    if len(labels) != report["total"]:
        raise ValueError(f"Incomplete report for {run}")
    return labels, report["details"]


def eligible(row):
    return (
        not row["excluded"]
        and row["visible_pass"]
        and row["final_solution"].strip() != ""
    )


def scored(path):
    rows = [r for r in records(path) if not r["excluded"]]
    for r, spread in zip(rows, panel(rows)):
        scores = r["candidate_scores"]
        if (
            len(scores) != 4
            or max(scores) != r["c"]
            or scores[r["selected_candidate_index"]] != r["c"]
        ):
            raise ValueError("Invalid best-of-four selection")
        if abs(spread - r["u"]) > 1e-10 or r["g"] not in (0, 1):
            raise ValueError("Panel or label mismatch")
        r["u"] = float(spread)
    return [r for r in rows if eligible(r)]


def multilingual():
    labels, _ = gold("replication_multilingual")
    rows = []
    for r in records(M / "rescoring_bundle.jsonl"):
        if r["candidate"] == r["committed_index_primary"] and eligible(r):
            r["g"] = labels.pop(r["instance_id"])
            r["selected_candidate_index"] = r["candidate"]
            if r["g"] is not None:
                rows.append(r)
    if labels:
        raise ValueError("Unpaired test reports")
    return rows


def attach_scores(rows, path):
    by_id = {r["instance_id"]: r for r in rows}
    extra = scored(path)
    if len(extra) != len(rows):
        raise ValueError("Mismatched Multilingual population")
    for r in extra:
        original = by_id.pop(r["instance_id"])
        if any(
            original[k] != r[k]
            for k in ("repo", "g", "selected_candidate_index", "split")
        ):
            raise ValueError("Multilingual metadata mismatch")
        original.update(c=r["c"], u=r["u"])


def judges(paths):
    scores = {}
    for path in paths:
        for r in records(path):
            if r["cond"] == "J1":
                key = (r["instance_id"], r["candidate"])
                scores.setdefault(r["judge"], {})[key] = float(r["p_resolved"])
    return scores


def paired(rows, tag):
    labels, details = gold("random_arm_" + tag)
    picks = {
        r["instance_id"]: int(r["model_name_or_path"][-1])
        for r in details
        if r["model_name_or_path"].startswith("random_arm_cand")
    }
    pairs = [r for r in rows if labels.get(r["instance_id"]) is not None]
    random_y = [labels[r["instance_id"]] == 0 for r in pairs]
    selected_y = [r["g"] == 0 for r in pairs]
    result = {
        "n": len(pairs),
        "random_failures": sum(random_y),
        "selected_failures": sum(selected_y),
    }
    if tag == "verified":
        other = []
        for r in pairs:
            index = picks[r["instance_id"]]
            if index == r["selected_candidate_index"]:
                raise ValueError("Random control overlaps selection")
            other.append(-r["candidate_scores"][index])
        result.update(
            random_auc=auc(random_y, other),
            selected_auc=auc(selected_y, [-r["c"] for r in pairs]),
        )
    return result


def summarize(rows):
    y = np.array([r["g"] == 0 for r in rows])
    sizes = [
        sum(
            line.startswith("+") and not line.startswith("+++")
            for line in r["final_solution"].splitlines()
        )
        for r in rows
    ]
    judge = {k: np.array([r["judges"][k] for r in rows]) for k in rows[0]["judges"]}
    return {
        "n": len(rows),
        "failures": int(y.sum()),
        "rate": float(y.mean()),
        "repos": len({r["group"] for r in rows}),
        "lines_added_auc": auc(y, sizes),
        "judges": {k: auc(y, -v) for k, v in judge.items()},
        "pair_disagreement": auc(y, [r["pair"] for r in rows]),
        "table9": judge_increments(rows) if all("u" in r for r in rows) else None,
        "table5": endpoint(rows) if all("u" in r for r in rows) else None,
    }


def agent_axis():
    labels = [gold(f"a7_agent_axis_cand{i}")[0] for i in range(4)]
    outcomes = {}
    empty = 0
    for r in records(D / "rescoring_bundle.jsonl"):
        key = r["instance_id"], r["candidate"]
        if not r["final_solution"].strip():
            empty += 1
            continue
        value = labels[key[1]].pop(key[0])
        if value is None:
            raise ValueError("Missing attempt label")
        outcomes[key] = value == 0
    if any(labels):
        raise ValueError("Unmatched attempts")
    y = list(outcomes.values())
    scores = judges(
        [D / f"judge_{name}.jsonl" for name in ("gpt5", "gpt-6-sol", "gpt-6-luna")]
    )
    models = {k: auc(y, [-v[key] for key in outcomes]) for k, v in scores.items()}
    for name in json.loads((ROOT / "inputs.json").read_text()):
        path = DATA / name
        if path.parent != D / "modal/prefix4k":
            continue
        raw = json.loads(path.read_text())
        models[raw["critic"]] = auc(
            y, [-raw["scores"][f"{i}#{j}"]["score"] for i, j in outcomes]
        )
    baseline, _ = gold("a13_gpt5mini_100_merged")
    if None in baseline.values():
        raise ValueError("Ungraded baseline")
    return {
        "empty": empty,
        "graded": len(y),
        "failed_tests": sum(y),
        "unconditional_failure": (empty + sum(y)) / (empty + len(y)),
        "mini_failure": list(baseline.values()).count(0) / len(baseline),
        "pool_auc": models,
        "selector_gate": max(models.values()) >= 0.65,
    }


def run(extra=None):
    v, m = scored(V / "pilot_free_scored.jsonl"), multilingual()
    result = {"upstream": REVISION}
    if extra:
        attach_scores(m, extra)
        result["supplement_sha256"] = hashlib.sha256(extra.read_bytes()).hexdigest()
    for tag, rows, directory in [("verified", v, V), ("multilingual", m, M)]:
        scores = judges(
            [directory / "llm_judges" / f"judgments{s}.jsonl" for s in ("", "_gpt6")]
        )
        for r in rows:
            key = (r["instance_id"], r["selected_candidate_index"])
            r["group"] = tag + ":" + r["repo"]
            r["judges"] = {name: table[key] for name, table in scores.items()}
        # Reverse the scale before ranking. With ties, reversing after ranking differs.
        probs = np.array(
            [[100 - r["judges"][k] for k in ("gpt-6-sol", "gpt-6-luna")] for r in rows]
        )
        reference = probs[[r["split"] == "train" for r in rows]]
        ranks = (reference[:, None, :] <= probs).mean(axis=0)
        for r, spread in zip(rows, ranks.std(axis=1, ddof=1)):
            r["pair"] = spread
        result[tag] = summarize(rows)
        result[tag]["paired"] = paired(rows, tag)
    result["pooled"] = summarize(v + m)
    result["agent_axis"] = agent_axis()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--multilingual-scores", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(args.offline)
    report = run(args.multilingual_scores)
    raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    print(raw)
    if args.output:
        args.output.write_text(raw + "\n")
