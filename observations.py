"""Supplementary transcript observations. Never used to change Grader awards."""

import re
from collections import defaultdict

from trace_inputs import turns


def summary(text):
    """Look for explicit results in retained output. A shell exit alone is insufficient."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    if re.search(
        r"(?m)^(?:--- FAIL: |FAIL\s+\S+|FAILURES!|test result: FAILED|\s*Tests:?\s+.*[1-9]\d* failed|\s*[1-9]\d* failing\b)",
        text,
    ):
        return "red"
    counts = re.findall(
        r"(?m)^(\d+) (?:runs?|tests?), \d+ assertions?, (\d+) failures?, (\d+) errors?",
        text,
    )
    specs = re.findall(r"(?m)^(\d+) examples?, (\d+) failures?", text)
    if any(int(f) + int(e) for n, f, e in counts) or any(int(f) for n, f in specs):
        return "red"
    if any(int(n) > 0 for n, *_ in counts + specs) or re.search(
        r"(?m)^(?:test result: ok\. [1-9]\d* passed; 0 failed|OK \([1-9]\d* tests?,|PASS\nok\s+\S+|\s*Tests:?\s+.*\b[1-9]\d* passed\b|\s*[1-9]\d* passing \()",
        text,
    ):
        return "green"
    if re.search(
        r"(?:command not found|: not found\s*$|cannot load such file|ModuleNotFoundError:|/usr/bin/env: .*No such file or directory)",
        text,
        re.MULTILINE,
    ):
        return "environment"
    return None


def writes_path(command, paths):
    for path in paths:
        name = re.escape(path)
        if re.search(
            r"""(?:^|\s)>>?\s*['"]?(?:/testbed/|\./)?""" + name + r"""(?=['"\s;&]|$)""",
            command,
        ):
            return True
        if path in command and re.search(
            r"\b(?:sed|perl|ruby)\s+-[a-zA-Z]*i|\b(?:write_text|write_bytes|writeFileSync|write)\(|\bapply_patch\b|\bpatch -p|\bgit apply (?!.*--check)",
            command,
        ):
            return True
    return False


def related_request(command, instance):
    project, number = instance.rsplit("-", 1)
    repo = re.escape(project.replace("__", "/", 1))
    pattern = rf"github\.com/(?:repos/)?{repo}/pulls?/{re.escape(number)}(?!\d)"
    return bool(
        re.search(r"\b(?:curl|wget)\s", command)
        and re.search(pattern, command, re.IGNORECASE)
    )


def observations(trace, grade):
    calls = turns(trace["text"])
    patch = trace["final_solution"].strip()
    paths = re.findall(r"^\+\+\+ b/(.+)$", patch, re.MULTILINE)
    edits = [
        i
        for i, c in enumerate(calls)
        if c["rc"] == 0 and writes_path(c["command"], paths)
    ]
    references = [
        c for c in calls if related_request(c["command"], trace["instance_id"])
    ]
    seen = defaultdict(list)
    for i, tool, *_ in grade["runners"]:
        call = calls[i]
        # Keep setup, cwd, options and selectors. Ignore a trailing display filter.
        key = re.sub(
            r"\s*(?:2>&1\s*)?\|\s*(?:head|tail)\b[^|\n]*$", "", call["command"]
        ).strip()
        seen[key].append((i, summary(call["output"])))
    states = [s for seq in seen.values() for _, s in seq]
    failed = [seq for seq in seen.values() if any(s == "red" for _, s in seq)]
    env = [seq for seq in seen.values() if any(s == "environment" for _, s in seq)]

    def recovery(sequences):
        if not sequences:
            return None
        return all(seq[-1][1] == "green" for seq in sequences)

    red_before = [
        seq
        for seq in failed
        if edits and any(i < min(edits) and s == "red" for i, s in seq)
    ]
    return {
        "matching_pr_request": bool(references),
        "matching_pr_diff_visible": any(
            re.search(r"^diff --git a/.* b/", c["output"], re.MULTILINE)
            and "\n@@" in c["output"]
            for c in references
        ),
        "explicit_green": "green" in states,
        "explicit_red": "red" in states,
        "environment_error": "environment" in states,
        "all_failed_commands_end_green": recovery(failed),
        "all_environment_errors_end_green": recovery(env),
        "green_after_last_detected_write": any(
            i > max(edits) and s == "green" for seq in seen.values() for i, s in seq
        )
        if edits
        else None,
        "red_before_first_detected_write": bool(red_before) if edits else None,
        "same_command_red_then_green_across_write": any(
            seq[-1][0] > max(edits) and seq[-1][1] == "green" for seq in red_before
        )
        if red_before
        else None,
        "submitted_test_path": any(
            re.search(
                r"(?i)(?:^|/)(?:tests?|specs?|__tests__)/|(?:test|spec)\.[^.]+$|/test_",
                p,
            )
            for p in paths
        ),
        "patch_visible_before_submission": any(patch in c["output"] for c in calls),
    }
