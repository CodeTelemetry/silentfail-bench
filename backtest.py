"""Join frozen CodeTelemetry grades to the released SWE-bench outcomes."""

import json
from collections import Counter

import numpy as np

from fetch import ROOT, prepare
from metrics import auc, interval, panel, predict
from observations import observations
from policy import checks
from reproduce import D, V, gold, judges, multilingual, records, scored
from trace_inputs import cohort, turns


def load_grades():
    policies = checks()
    if policies != json.loads((ROOT / "grader.json").read_text()):
        raise ValueError("Policy changed")
    expected = [p["id"].split(".")[1] for p in policies]
    rows = {}
    traces = dict(cohort())
    for row in records(ROOT / "grades.jsonl"):
        key = row["key"]
        trace = traces.pop(key)
        calls = turns(trace["text"])
        if (
            list(row["checks"]) != expected
            or len(row["runners"]) != row["checks"]["runner"][1]
        ):
            raise ValueError("Invalid evidence")
        for status, n, last, unknown, steps in row["checks"].values():
            if len(steps) != min(n, 20) or any(i < 0 or i >= len(calls) for i in steps):
                raise ValueError("Evidence outside trajectory")
        if [a[0] for a in row["runners"][:20]] != row["checks"]["runner"][4]:
            raise ValueError("Runner step mismatch")
        active = [
            (p["weight"], x[0])
            for p, x in zip(policies, row["checks"].values())
            if x[0] != "not_applicable"
        ]
        total = sum(w for w, s in active)
        if row["score"] != 100 * sum(w for w, s in active if s == "satisfied") / total:
            raise ValueError("Unexpected score")
        rows[key] = row
    if traces:
        raise ValueError("Missing grades")
    return rows


def compare(y, groups, selector, signal, fixed=False):
    if fixed:
        selector = -selector
    scores = np.empty((2, len(y)))
    for group in np.unique(groups):
        test = groups == group
        scores[0, test] = predict(selector[:, None], y, test, fixed)
        scores[1, test] = predict(np.column_stack([selector, signal]), y, test, fixed)
    base, full = [auc(y, p) for p in scores]
    return {
        "base": base,
        "augmented": full,
        "delta": full - base,
        "ci": interval(y, groups, scores, 12 if fixed else 11),
    }


def evaluate(rows):
    y = np.array([r["failed"] for r in rows])
    groups = np.array([r["repo"] for r in rows])
    risk = np.array([-r["score"] for r in rows])
    result = {
        "n": len(rows),
        "failures": int(y.sum()),
        "repos": len(set(groups)),
        "grader_auc": auc(y, risk),
        "grader_ci": interval(y, groups, [risk], 0),
        "checks": {},
    }
    for key in rows[0]["checks"]:
        values = [r["checks"][key] for r in rows]
        hit = np.array([v[0] == "satisfied" for v in values])
        result["checks"][key] = {
            "status": dict(Counter(v[0] for v in values)),
            "unproven": sum(v[3] for v in values),
            "unknown_last": sum(v[2] == "unknown" for v in values),
            "failures_with": int(y[hit].sum()),
            "failures_without": int(y[~hit].sum()),
            "absence_auc": auc(y, ~hit) if hit.any() and not hit.all() else None,
        }
    result["supplementary"] = {}
    for key in rows[0]["context"]:
        mask = np.array([r["context"][key] is True for r in rows])
        result["supplementary"][key] = {
            "yes": int(mask.sum()),
            "failed_when_yes": int(y[mask].sum()),
            "unknown_or_inapplicable": sum(r["context"][key] is None for r in rows),
        }
    return result


def report():
    grades = load_grades()
    labels = [gold(f"a7_agent_axis_cand{i}")[0] for i in range(4)]
    all_rows = {
        f"{r['instance_id']}#{r['candidate']}": r
        for r in records(D / "rescoring_bundle.jsonl")
    }
    for k, r in grades.items():
        trace = all_rows[k]
        r["context"] = observations(trace, r)
        outcome = labels[trace["candidate"]].pop(trace["instance_id"])
        if outcome not in (0, 1):
            raise ValueError("Ungraded attempt")
        r.update(failed=outcome == 0, repo=trace["repo"], split=trace["split"])
    if any(labels):
        raise ValueError("Unmatched labels")
    output = {"pool": evaluate(list(grades.values()))}
    output["exclude_matching_pr"] = evaluate(
        [r for r in grades.values() if not r["context"]["matching_pr_request"]]
    )
    pairs = []
    for task in {k.rsplit("#", 1)[0] for k in grades}:
        attempts = [grades[f"{task}#{i}"] for i in range(4) if f"{task}#{i}" in grades]
        for fail in attempts:
            for passed in attempts:
                if fail["failed"] and not passed["failed"]:
                    pairs.append(
                        (
                            fail["score"] - passed["score"],
                            int(fail["checks"]["runner"][0] == "satisfied")
                            - int(passed["checks"]["runner"][0] == "satisfied"),
                            task,
                        )
                    )
    output["within_task"] = {
        "tasks": len({t for a, b, t in pairs}),
        "pairs": len(pairs),
        "failed_scored_higher": sum(a > 0 for a, b, t in pairs),
        "failed_scored_lower": sum(a < 0 for a, b, t in pairs),
        "only_failure_invoked": sum(b > 0 for a, b, t in pairs),
        "only_pass_invoked": sum(b < 0 for a, b, t in pairs),
    }
    j = judges([D / "judge_gpt5.jsonl"])["gpt-5"]
    judge = {f"{i}#{n}": v for (i, n), v in j.items()}
    models = [
        json.loads((ROOT / "inputs" / p).read_text())
        for p in json.loads((ROOT / "inputs.json").read_text())
        if "/modal/prefix4k/" in p
    ]
    selector = next(m for m in models if m["critic"].endswith("Qwen3-4B"))
    four = {k: v["score"] for k, v in selector["scores"].items()}
    for name, score in [("gpt5", judge), ("reward4b", four)]:
        selected = []
        for task in sorted({t["instance_id"] for t in all_rows.values()}):
            k = max([f"{task}#{i}" for i in range(4)], key=score.__getitem__)
            if k in grades and all_rows[k]["visible_pass"]:
                selected.append(
                    dict(
                        grades[k],
                        c=score[k],
                        audit_scores={
                            m["critic"]: m["scores"][k]["score"]
                            for m in models
                            if m is not selector
                        },
                    )
                )
        res = evaluate(selected)
        y = np.array([r["failed"] for r in selected])
        groups = np.array([r["repo"] for r in selected])
        c = np.array([r["c"] for r in selected])
        u = panel(selected)
        risk = np.array([-r["score"] for r in selected])
        res.update(
            selector_auc=auc(y, -c),
            panel_auc=auc(y, u),
            add_grader=compare(y, groups, c, risk),
            add_panel=compare(y, groups, c, u),
            fixed_grader=compare(y, groups, c, risk, True),
            fixed_panel=compare(y, groups, c, u, True),
        )
        filtered = [r for r in selected if not r["context"]["matching_pr_request"]]
        res["exclude_matching_pr"] = {
            "n": len(filtered),
            "grader_auc": auc(
                [r["failed"] for r in filtered], [-r["score"] for r in filtered]
            ),
        }
        output[name] = res
    for tag, rows, field in [
        ("verified", scored(V / "pilot_free_scored.jsonl"), "trajectory_text"),
        ("multilingual", multilingual(), "text"),
    ]:
        output[tag] = {
            "n": len(rows),
            "tool_results": sum(r[field].count("## tool\n") for r in rows),
            "paired_commands": sum(
                len(turns(r[field]))
                for r in rows
                if "```mswea_bash_command" in r[field].partition("## assistant")[2]
            ),
            "patch_visible_before_exit": sum(
                any(
                    r["final_solution"].strip() in b.split("## assistant")[0]
                    for b in r[field].split("## tool\n")[1:]
                )
                for r in rows
            ),
            "grader_auc": None,
        }
    return output


if __name__ == "__main__":
    prepare(offline=True)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
