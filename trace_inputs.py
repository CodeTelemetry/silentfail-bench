"""Read mini-SWE-agent shell turns as inert data. Never evaluate their contents."""

import json
import re

from fetch import prepare
from reproduce import D, records

TURN = re.compile(r"^## assistant\n", re.MULTILINE)
COMMAND = re.compile(r"^```mswea_bash_command\n(.*?)\n```", re.DOTALL | re.MULTILINE)


def turns(text):
    calls = []
    for turn in TURN.split(text)[1:]:
        action, sep, response = turn.partition("\n## user\n")
        if not sep and "\n## exit\n" in action:
            break
        commands = COMMAND.findall(action)
        if len(commands) != 1 or not sep:
            raise ValueError("Ambiguous tool turn")
        code = re.match(r"<returncode>(-?\d+)</returncode>", response)
        if not code and not response.startswith("<exception>"):
            raise ValueError("Missing response")
        output = re.search(r"<output>\n?(.*?)</output>", response, re.DOTALL)
        calls.append(
            {
                "command": commands[0],
                "rc": int(code[1]) if code else None,
                "output": output[1] if output else response,
            }
        )
    return calls


def cohort():
    for row in records(D / "rescoring_bundle.jsonl"):
        if row["final_solution"].strip():
            yield f"{row['instance_id']}#{row['candidate']}", row


if __name__ == "__main__":
    prepare(offline=True)
    print(json.dumps({k: turns(r["text"]) for k, r in cohort()}))
