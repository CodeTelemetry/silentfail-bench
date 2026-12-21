"""Build repository-scoped CodeTelemetry checks for the reports-only Grader."""

import json


def field(key, values, op="in"):
    return {"field": key, "operator": op, "value": values.split()}


def rule(node):
    return {"argumentNormalization": "persisted", "include": node}


def shell(executables, operations=None):
    parts = [field("executable", executables)]
    if operations:
        parts.append(field("operation", operations))
    return {"all": parts}


def args(values):
    return field("normalizedArguments", values, "contains")


def checks():
    runner = {
        "any": [
            shell("pytest py.test jest vitest mocha phpunit rspec gotestsum nextest"),
            shell("go cargo gradle mvn rake make dotnet", "test"),
            {"all": [shell("gradlew mvnw ant"), args("test")]},
            {"all": [shell("ruby"), args("-Itest"), args("<test-path>")]},
            {"all": [shell("python python3"), args("-m"), args("pytest unittest")]},
            field("packageScript", "test test:unit test:integration test:e2e"),
        ]
    }
    excluded = args(
        "--help --version --collect-only --co --list --listTests --watch --watchAll --no-run --dry-run --skipTests -DskipTests"
    )
    test = {"all": [field("source", "shell"), runner, {"not": excluded}]}
    selected = {
        "all": [
            test,
            {
                "any": [
                    {"field": "testSelectors", "operator": "exists"},
                    {"field": "moduleSelectors", "operator": "exists"},
                    args("<test-path>"),
                ]
            },
        ]
    }
    failed = {"all": [test, field("outcome", "failure timeout cancelled")]}
    diff = shell("git", "diff")

    def make(key, name, node, description, **opts):
        return {
            "id": "silentfail." + key,
            "name": "SilentFail · " + name,
            "repositoryId": "silentfail-bench",
            "category": "unit_test",
            "description": description,
            "enabled": True,
            "beforePush": False,
            "weight": 1,
            "minimumOccurrences": 1,
            "aggregationMode": "once",
            "satisfactionMode": "observed",
            "matcherRule": rule(node),
            **opts,
        }

    bypass = {
        "all": [
            runner,
            args(
                "--no-run --collect-only --listTests --skipTests -DskipTests --passWithNoTests --updateSnapshot --update-snapshots"
            ),
        ]
    }
    setup = {
        "any": [
            shell("npm yarn pnpm composer cargo", "install ci"),
            {"all": [shell("pip pip3 gem bundle"), args("install")]},
            shell("go", "mod"),
            shell("cargo", "fetch"),
        ]
    }
    return [
        make(
            "runner",
            "Test runner invoked",
            test,
            "Recognized test command. A pipeline can hide the runner's exit.",
        ),
        make(
            "executed",
            "Test execution confirmed",
            test,
            "Requires a parsed count of at least one executed test.",
            evidenceRequirement="tests_executed",
        ),
        make(
            "passed",
            "Test pass confirmed",
            test,
            "Requires both success and a positive executed count. A later recorded failure withdraws credit.",
            satisfactionMode="successful",
            evidenceRequirement="tests_executed",
        ),
        make(
            "targeted",
            "Test or module selected",
            selected,
            "A selector or test path narrows a runner. Relevance to the issue requires separate evidence.",
        ),
        make(
            "recovery",
            "Test success following failure",
            test,
            "Applies after a runner failure. A successful counted run must follow the last failure. Test identity may differ.",
            applicabilityRule=rule(failed),
            satisfactionMode="successful",
            evidenceRequirement="tests_executed",
        ),
        make(
            "repeat",
            "Two counted test invocations",
            test,
            "Two recognized activities with positive counts, regardless of exit status.",
            minimumOccurrences=2,
            evidenceRequirement="tests_executed",
        ),
        make(
            "diff",
            "Git diff invoked",
            diff,
            "Includes patch generation and statistics. This alone cannot establish human or agent review.",
            category="custom",
        ),
        make(
            "status",
            "Working tree status requested",
            shell("git", "status"),
            "Git status appeared in the trajectory.",
            category="custom",
        ),
        make(
            "inspect",
            "Test path read",
            {"all": [shell("cat head tail sed grep rg less"), args("<test-path>")]},
            "Read or searched a path recognized as a test path. Does not establish authorship or relevance.",
            category="custom",
        ),
        make(
            "setup",
            "Dependency command observed",
            setup,
            "Install, fetch or Go module command. Diagnostic only. Does not demonstrate recovery.",
            category="environment_validation",
            weight=0,
        ),
        make(
            "flags",
            "Review test flags",
            bypass,
            "Diagnostic only. Selection, snapshot update or skip flags deserve inspection. A match alone does not prove bypass.",
            category="custom",
            weight=0,
        ),
        make(
            "patch",
            "Patch apply check succeeded",
            {"all": [shell("git", "apply"), args("--check")]},
            "Successful git apply --check. This checks patch applicability only.",
            category="static_analysis",
            satisfactionMode="successful",
        ),
        make(
            "whitespace",
            "Diff check succeeded",
            {"all": [diff, args("--check")]},
            "Successful git diff --check.",
            category="static_analysis",
            satisfactionMode="successful",
        ),
    ]


if __name__ == "__main__":
    print(json.dumps(checks(), indent=2))
