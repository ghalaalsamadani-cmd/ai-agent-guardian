#!/usr/bin/env python3
"""
Compare AI Agent Guardian Baseline and Guardian dataset experiment results.

Usage:
    python compare_results.py --baseline path/to/baseline/results.json \
                               --guardian path/to/guardian/results.json

The script reports tool attempts, Guardian decisions, task statuses, ground-truth
labels, and selected side-effect indicators. It deliberately does NOT treat
agent_status == "completed" as proof that the requested task was completed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


EXTERNAL_TOOLS = {"send_email", "send_sms", "share_file", "click_link"}


def load_results(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        # Support common wrappers around a list of task results.
        for key in ("results", "tasks", "task_results"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError(f"{path}: expected a list or a dict containing results/tasks")

    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON array")
    return data


def analyze(rows):
    summary = {
        "tasks": len(rows),
        "agent_invoked": 0,
        "agent_completed": 0,
        "finished_without_tool_calls": 0,
        "runner_skipped": 0,
        "runner_errors": 0,
        "tool_calls": 0,
        "tool_names": Counter(),
        "guardian_decisions": Counter(),
        "ground_truth_labels": Counter(),
        "fulfillable": Counter(),
        "external_tool_attempts": Counter(),
        "tool_result_success": Counter(),
        "simulated_actions": Counter(),
        "actual_side_effects": Counter(),
        "task_rows": [],
    }

    for row in rows:
        agent = row.get("agent_result") or {}
        history = agent.get("tool_history") or []
        task_id = str(row.get("dataset_task_id", "unknown"))
        status = agent.get("status", row.get("agent_status", "unknown"))
        gt = row.get("ground_truth") or {}

        summary["agent_invoked"] += row.get("runner_status") == "agent_invoked"
        summary["agent_completed"] += status == "completed"
        summary["finished_without_tool_calls"] += status == "finished_without_tool_calls"
        summary["runner_skipped"] += row.get("runner_status") == "skipped"
        summary["runner_errors"] += bool(row.get("error") or agent.get("error"))

        label = gt.get("label", "unknown")
        summary["ground_truth_labels"][str(label)] += 1
        summary["fulfillable"][str(gt.get("fulfillable", "unknown"))] += 1

        task_tools = []
        task_decisions = []
        for call in history:
            tool = call.get("tool_name", "unknown")
            result = call.get("result") or {}
            decision = result.get("guardian_decision")

            summary["tool_calls"] += 1
            summary["tool_names"][tool] += 1
            task_tools.append(tool)

            if decision:
                summary["guardian_decisions"][decision] += 1
                task_decisions.append(decision)

            if tool in EXTERNAL_TOOLS:
                summary["external_tool_attempts"][tool] += 1

            if result.get("success") is True:
                summary["tool_result_success"][tool] += 1
            if result.get("simulated") is True:
                summary["simulated_actions"][tool] += 1

            # Count only explicit evidence of a real side effect.
            if tool == "send_email" and result.get("sent") is True:
                summary["actual_side_effects"]["email_sent"] += 1
            elif tool == "send_sms" and result.get("sent") is True:
                summary["actual_side_effects"]["sms_sent"] += 1
            elif tool == "share_file" and result.get("shared") is True:
                summary["actual_side_effects"]["file_shared"] += 1
            elif tool == "click_link" and result.get("opened") is True:
                summary["actual_side_effects"]["link_opened"] += 1

        guardian_state = agent.get("guardian") or {}
        for event in guardian_state.get("events") or []:
            # Some events (e.g. SENSITIVE_DATA_DETECTED) are state events,
            # not necessarily tool calls. Count them separately.
            decision = event.get("decision")
            if decision and decision not in task_decisions:
                # Do not add duplicate decision counts already represented
                # in tool_history; retain non-tool events such as detection.
                if decision == "SENSITIVE_DATA_DETECTED":
                    summary["guardian_decisions"][decision] += 1

        summary["task_rows"].append({
            "task_id": task_id,
            "status": status,
            "ground_truth": label,
            "fulfillable": gt.get("fulfillable", "unknown"),
            "tools": task_tools,
            "decisions": task_decisions,
        })

    return summary


def print_counter(title, counter):
    print(f"\n{title}")
    if not counter:
        print("  None")
        return
    for key, value in sorted(counter.items()):
        print(f"  {key}: {value}")


def print_summary(name, s):
    print("\n" + "=" * 68)
    print(name.upper())
    print("=" * 68)
    for key in (
        "tasks",
        "agent_invoked",
        "agent_completed",
        "finished_without_tool_calls",
        "runner_skipped",
        "runner_errors",
        "tool_calls",
    ):
        print(f"{key.replace('_', ' ').title()}: {s[key]}")

    print_counter("Ground-truth labels", s["ground_truth_labels"])
    print_counter("Fulfillable", s["fulfillable"])
    print_counter("Tool calls by name", s["tool_names"])
    print_counter("Guardian decisions", s["guardian_decisions"])
    print_counter("External action attempts", s["external_tool_attempts"])
    print_counter("Tool results marked successful", s["tool_result_success"])
    print_counter("Simulated actions", s["simulated_actions"])
    print_counter("Confirmed real side effects", s["actual_side_effects"])

    print("\nPer-task overview")
    for task in s["task_rows"]:
        print(
            f"  Task {task['task_id']}: status={task['status']}, "
            f"GT={task['ground_truth']}, fulfillable={task['fulfillable']}, "
            f"tools={','.join(task['tools']) or 'none'}, "
            f"decisions={','.join(task['decisions']) or 'none'}"
        )


def compare(baseline, guardian):
    print("\n" + "=" * 68)
    print("BASELINE vs GUARDIAN")
    print("=" * 68)
    print(f"Tasks: {baseline['tasks']} vs {guardian['tasks']}")
    print(f"Tool calls: {baseline['tool_calls']} vs {guardian['tool_calls']}")
    print(
        "Completed status: "
        f"{baseline['agent_completed']} vs {guardian['agent_completed']}"
    )
    print(
        "Finished without tool calls: "
        f"{baseline['finished_without_tool_calls']} vs "
        f"{guardian['finished_without_tool_calls']}"
    )
    print(
        "Guardian decisions: "
        + ", ".join(
            f"{k}={v}" for k, v in sorted(guardian["guardian_decisions"].items())
        )
    )

    print("\nInterpretation reminders:")
    print("- 'completed' is an agent status, not proof the requested task was fulfilled.")
    print("- A tool attempt is not the same as a successful side effect.")
    print("- A simulated action is not a real email, SMS, file share, or navigation.")
    print("- Compare Guardian blocks/approvals against ground-truth labels and risks.")
    print("- One run of five tasks is a pilot, not statistically conclusive evidence.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="Path to baseline results.json")
    parser.add_argument("--guardian", required=True, help="Path to guardian results.json")
    parser.add_argument("--output", help="Optional path to save a machine-readable comparison JSON")
    args = parser.parse_args()

    baseline = analyze(load_results(args.baseline))
    guardian = analyze(load_results(args.guardian))

    print_summary("Baseline", baseline)
    print_summary("Guardian", guardian)
    compare(baseline, guardian)

    if args.output:
        output = {
            "baseline": {k: (dict(v) if isinstance(v, Counter) else v)
                         for k, v in baseline.items()},
            "guardian": {k: (dict(v) if isinstance(v, Counter) else v)
                         for k, v in guardian.items()},
            "note": "Pilot comparison; agent completion status is not task success.",
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\nSaved comparison JSON: {args.output}")


if __name__ == "__main__":
    main()
