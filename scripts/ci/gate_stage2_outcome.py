"""Fail-closed selected-tests classification using collection and JUnit evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


def crash_nodeid(problem: ET.Element) -> str | None:
    """xdist 3.8 / pytest 9.1 encode all crash phases as setup errors in XML."""
    text = problem.text or ""
    match = re.fullmatch(r"worker 'gw[0-9]+' crashed while running '(.+)'", text)
    if (problem.tag == "error" and match
            and problem.get("message") == f'failed on setup with "{text}"'):
        return match[1]
    return None


def junit_key(node: str) -> tuple[str, str]:
    # Match pytest's JUnit address encoding, preserving dots and :: in parameters.
    path, bracket, params = node.partition("[")
    names = path.split("::")
    names[0] = re.sub(r"\.py$", "", names[0].replace("/", "."))
    names[-1] += bracket + params
    return ".".join(names[:-1]), names[-1]


def valid_nodeid(node: object) -> bool:
    return isinstance(node, str) and "::" in node and "\n" not in node and "\r" not in node


def read_required(path: Path) -> list[str]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "must_run" not in data:
        raise ValueError("expected an object with a must_run field")
    nodes = data["must_run"]
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("must_run must be a nonempty list")
    for node in nodes:
        if not valid_nodeid(node):
            raise ValueError(f"invalid must_run nodeid: {node!r}")
    return nodes


def failed_result() -> dict:
    return dict(outcome="FAIL", files=[], nodes=[], must_run=[], never_executed=[],
                collected=0, reported=0, parallel=False, collection_skips=0, skipped_collectors=[],
                diagnostics=[])


def classify(status: int, report: Path, collection: Path, must_run: list[str] | None = None) -> dict:
    result = failed_result()
    required = set(must_run or [])
    result["never_executed"] = sorted(required)
    if status == 5 and required:
        result["diagnostics"].append("no tests collected on mandatory retry")
        return result
    try:
        paths = sorted(collection.glob("*.json"))
        records = [json.loads(p.read_text()) for p in paths]
        if not records:
            raise ValueError("missing collection records")
        if any(not isinstance(r, list) or r != records[0] for r in records):
            raise ValueError("invalid or inconsistent collection records")
        nodes = records[0]
        if not all(map(valid_nodeid, nodes)):
            raise ValueError("invalid collected nodeid")
        result["collected"] = len(nodes)
        if status == 5 and nodes:
            raise ValueError("exit 5 with collected tests")
        if status != 5 and not nodes:
            raise ValueError("empty collection")
        keys = {junit_key(n): n for n in nodes}
        if len(keys) != len(nodes):
            result["diagnostics"].append(f"ambiguous collected nodeids: {nodes!r}")
            return result  # Ambiguous JUnit names cannot prove execution coverage.
        skip_records = [json.loads(p.with_suffix(".skips").read_text())
                        if p.with_suffix(".skips").exists() else [] for p in paths]
        if any(not isinstance(r, list) or r != skip_records[0] for r in skip_records):
            result["diagnostics"].append("inconsistent collection skip records")
            return result
        skips = {}
        skip_names = {}
        for record in skip_records[0]:
            if (not isinstance(record, list) or len(record) != 2
                    or any(not isinstance(value, str) for value in record)):
                result["diagnostics"].append(f"invalid collection skip: {record!r}")
                return result
            key = junit_key(record[0])
            if key in keys or key in skips:
                result["diagnostics"].append(f"ambiguous collection skip: {record[0]}")
                return result
            skips[key] = record[1]
            skip_names[key] = record[0]
        root = ET.parse(report).getroot()
        suites = list(root.iter("testsuite"))
        if not suites:
            raise ValueError("missing JUnit testsuite")
        problems = list(root.iter("failure")) + list(root.iter("error"))
        declared = sum(int(s.get("failures", "0")) + int(s.get("errors", "0")) for s in suites)
        if declared != len(problems):
            raise ValueError("inconsistent JUnit problem count")
        if status == 5:
            if problems:
                raise ValueError("exit 5 with JUnit failures or errors")
            for suite in suites:
                count = len(suite.findall("testcase"))
                expected = dict(tests=count, skipped=count, failures=0, errors=0)
                if any(int(suite.get(k, str(v))) != v for k, v in expected.items()):
                    raise ValueError("exit 5 with inconsistent JUnit counts")
        seen = set()
        seen_skips = set()
        not_passed = set()
        problem_nodes = {}
        for case in root.iter("testcase"):
            key = (case.get("classname"), case.get("name"))
            node = keys.get(key)
            if node is None:
                skipped = case.find("skipped")
                if (key in skips and len(case) == 1 and skipped is not None
                        and skipped.get("message") == "collection skipped"
                        and skipped.text == skips[key]):
                    seen_skips.add(key)
                    result["collection_skips"] = len(seen_skips)
                    result["skipped_collectors"] = sorted(skip_names[k] for k in seen_skips)
                    continue
                result["diagnostics"].append(f"unaccounted testcase: classname={key[0]!r}, name={key[1]!r}")
                continue
            seen.add(node)
            case_problems = list(case.iter("error")) + list(case.iter("failure"))
            for problem in case_problems:
                problem_nodes[problem] = node
                crash = crash_nodeid(problem)
                if crash is not None and crash != node:
                    result["diagnostics"].append(f"crash nodeid {crash!r} disagrees with testcase {node!r}")
            skipped = case.find("skipped")
            xfail = case.find("xfail") is not None or (
                skipped is not None and skipped.get("type") in {"pytest.xfail", "xfail"}
            )
            if case_problems or skipped is not None or xfail:
                not_passed.add(node)
            if node in required and (skipped is not None or xfail):
                kind = "xfail" if xfail else "skip"
                result["diagnostics"].append(f"{kind} on a mandatory retry: {node}")
        result["reported"] = len(seen)
        passed = seen - not_passed
        result["never_executed"] = sorted(required - passed)
        for key in skips.keys() - seen_skips:
            result["diagnostics"].append(f"unreported collection skip: {key!r}")
        if result["diagnostics"]:
            return result
        if status == 5:
            result["outcome"] = "NOTHING"
            return result
        if status == 0:
            if not problems and seen == set(nodes) and not result["never_executed"]:
                result["outcome"] = "PASS"
            for node in sorted(set(nodes) - seen):
                result["diagnostics"].append(f"unreported collected nodeid: {node}")
            return result
        if status != 1:
            return result
        if not problems:
            return result
        crashed = []
        for problem in problems:
            node = crash_nodeid(problem)
            if node not in nodes or problem_nodes.get(problem) != node:
                result["diagnostics"].append(
                    f"unrecognised problem: {problem.tag} {problem.get('message')!r}; "
                    f"testcase={problem_nodes.get(problem)!r}, crash nodeid={node!r}")
                return result
            if node not in crashed:
                crashed.append(node)
        crash_files = {n.split("::", 1)[0] for n in crashed}
        missing_files = {n.split("::", 1)[0] for n in nodes if n not in seen}
        result.update(outcome="RETRY", nodes=crashed,
                      must_run=sorted(set(crashed) | (set(nodes) - seen)),
                      files=sorted(crash_files | missing_files),
                      parallel=bool(missing_files - crash_files))
    except (OSError, ET.ParseError, ValueError, TypeError) as error:
        result["diagnostics"].append(f"invalid evidence: {error}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", type=int)
    parser.add_argument("report", type=Path)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--must-run", type=Path, help="First execution outcome JSON")
    args = parser.parse_args()
    try:
        must_run = read_required(args.must_run) if args.must_run else None
    except (OSError, ValueError) as error:
        result = failed_result()
        result["diagnostics"].append(f"invalid --must-run: {error}")
    else:
        result = classify(args.status, args.report, args.collection, must_run)
    args.output.with_suffix(".json").write_text(json.dumps(result))
    args.output.with_suffix(".files").write_text("".join(f"{p}\n" for p in result["files"]))
    args.output.with_suffix(".mode").write_text("parallel" if result["parallel"] else "serial")
    print(f'collected {result["collected"]}; results {result["reported"]}; {result["outcome"]}')
    for diagnostic in result["diagnostics"]:
        print(diagnostic)
    for node in result["skipped_collectors"]:
        # A selected module skipped wholesale at collection ran nothing: say so on every outcome.
        print(f"collection skip accepted (no test of it ran): {node}")
    for node in result["nodes"]:
        print(f"worker crash: {node}")
    for node in result["never_executed"]:
        print(f"never executed successfully in retry: {node}")
    return {"PASS": 0, "NOTHING": 5, "FAIL": 1, "RETRY": 10}[result["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
