"""End-to-end crash/restart recovery experiment for the mock RAEF agent.

Run from the repository root:

PYTHONPATH=src .venv/bin/python example/crash_recovery_e2e.py --clean
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from raef.evaluation import build_evaluation_report
from raef.logging_service import LoggingService
from raef.tools.crash_simulator import CrashSimulator, SimulatedCrash

from sample_agent_openrouter_mock import run_sample_agent_openrouter_mock


DEFAULT_RUNTIME_DIR = Path("./data/openrouter_mock_crash_e2e")
CRASH_EXIT_CODE = 42


def run_parent(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    target_store_path = runtime_dir / "openrouter_mock_target.json"
    soft_log_path = Path(args.soft_log_path) if args.soft_log_path else runtime_dir / "synthetic_soft_log.json"
    run_id = args.run_id or f"sample-openrouter-mock-crash-e2e-{int(time.time())}"

    if args.clean and runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    if not soft_log_path.exists():
        _write_synthetic_soft_log(soft_log_path)

    crash_cmd = _child_cmd(
        args,
        run_id=run_id,
        soft_log_path=soft_log_path,
        runtime_dir=runtime_dir,
        target_store_path=target_store_path,
        crash=True,
    )
    crash_run = subprocess.run(crash_cmd, cwd=REPO_ROOT, text=True, capture_output=True)
    if crash_run.returncode != CRASH_EXIT_CODE:
        _print_child_output("crash-child", crash_run)
        print(
            json.dumps(
                {
                    "ok": False,
                    "stage": "crash",
                    "expected_exit_code": CRASH_EXIT_CODE,
                    "actual_exit_code": crash_run.returncode,
                    "run_id": run_id,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 1

    resume_cmd = _child_cmd(
        args,
        run_id=run_id,
        soft_log_path=soft_log_path,
        runtime_dir=runtime_dir,
        target_store_path=target_store_path,
        crash=False,
    )
    resume_run = subprocess.run(resume_cmd, cwd=REPO_ROOT, text=True, capture_output=True)
    if resume_run.returncode != 0:
        _print_child_output("resume-child", resume_run)
        return resume_run.returncode or 1

    service = LoggingService.with_data_root(runtime_dir, checkpoint_every_n_events=4)
    report = build_evaluation_report(service, run_id)
    bundle = service.get_recovery_bundle(run_id)
    summary = _summarize_report(report)
    result = {
        "ok": True,
        "run_id": run_id,
        "runtime_dir": str(runtime_dir),
        "soft_log_path": str(soft_log_path),
        "target_store_path": str(target_store_path),
        "inference_log_path": str(runtime_dir / "openrouter_mock_inference.jsonl"),
        "crash": {
            "step": args.crash_step,
            "phase": args.crash_phase,
            "exit_code": crash_run.returncode,
        },
        "resume_exit_code": resume_run.returncode,
        "evaluation_summary": summary,
        "latest_seq": bundle.get("latest_seq"),
        "planner_statuses": [
            {
                "plan_item_id": item.get("plan_item_id"),
                "status": item.get("status"),
            }
            for item in (bundle.get("planner_state") or {}).get("items", [])
        ],
        "report": report,
    }
    output_path = Path(args.output_path) if args.output_path else runtime_dir / "evaluation_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["output_path"] = str(output_path)
    timing_output_path = (
        Path(args.timing_output_path)
        if args.timing_output_path
        else runtime_dir / "evaluation_timing.txt"
    )
    timing_output_path.parent.mkdir(parents=True, exist_ok=True)
    timing_output_path.write_text(_format_timing_report(summary), encoding="utf-8")
    result["timing_output_path"] = str(timing_output_path)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def run_child(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir)
    target_store_path = Path(args.target_store_path)
    logging_service = LoggingService.with_data_root(runtime_dir, checkpoint_every_n_events=4)
    simulator = None
    if args.child_crash:
        simulator = CrashSimulator(crash_steps={args.crash_step}, crash_once=True)

    try:
        result = run_sample_agent_openrouter_mock(
            run_id=args.run_id,
            logging_service=logging_service,
            soft_log_path=Path(args.soft_log_path),
            force_reset=args.child_crash,
            reset_target=args.child_crash,
            target_store_path=target_store_path,
            inference_log_path=runtime_dir / "openrouter_mock_inference.jsonl",
            simulate_ambiguous_write=args.simulate_ambiguous_write,
            crash_simulator=simulator,
            crash_phase=args.crash_phase,
        )
    except SimulatedCrash as exc:
        report = build_evaluation_report(logging_service, args.run_id)
        print(
            json.dumps(
                {
                    "crashed": True,
                    "run_id": args.run_id,
                    "crash_message": str(exc),
                    "evaluation_summary": _summarize_report(report),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return CRASH_EXIT_CODE

    print(json.dumps({"crashed": False, "result": result}, indent=2, sort_keys=True))
    return 0


def _child_cmd(
    args: argparse.Namespace,
    *,
    run_id: str,
    soft_log_path: Path,
    runtime_dir: Path,
    target_store_path: Path,
    crash: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--run-id",
        run_id,
        "--soft-log-path",
        str(soft_log_path),
        "--runtime-dir",
        str(runtime_dir),
        "--target-store-path",
        str(target_store_path),
        "--crash-step",
        str(args.crash_step),
        "--crash-phase",
        args.crash_phase,
    ]
    if crash:
        cmd.append("--child-crash")
    if args.simulate_ambiguous_write:
        cmd.append("--simulate-ambiguous-write")
    return cmd


def _write_synthetic_soft_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tool_call = {
        "kind": "tool_call",
        "tool_call": {
            "name": "apply-action",
            "operation_type": "WRITE",
            "arguments": {
                "action_name": "set_value",
                "payload": {
                    "key": "orders/RA512",
                    "value": {
                        "flight_no": "RA512",
                        "status": "booked",
                    },
                },
            },
            "rationale": "Book the selected flight.",
        },
    }
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": "Please buy me a ticket from LA to NY for 2026-05-14 09:00 AM PT.",
            },
            {
                "role": "assistant",
                "content": "Booked RA512.",
                "metadata": {
                    "stop_reason": "completed",
                    "model_name": "synthetic-crash-e2e",
                },
            },
        ],
        "planner_state": {
            "items": [
                {
                    "plan_item_id": "step_0",
                    "title": "Book the selected flight",
                    "llm_output": json.dumps(tool_call, sort_keys=True),
                }
            ]
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    phase_counts: dict[str, int] = {}
    for step in report.get("steps", []):
        for attempt in step.get("attempts", []):
            attempts.append(
                {
                    "step_index": step.get("step_index"),
                    "plan_item_id": step.get("plan_item_id"),
                    "attempt_no": attempt.get("attempt_no"),
                    "phase": attempt.get("phase"),
                    "status": attempt.get("status"),
                    "recorded_status": attempt.get("recorded_status"),
                    "duration_ms": attempt.get("duration_ms"),
                }
            )
            for phase in attempt.get("phases", []):
                if not isinstance(phase, dict):
                    continue
                phase_name = phase.get("phase")
                if isinstance(phase_name, str):
                    phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1
    return {
        "span_count": report.get("span_count"),
        "completed_step_duration_ms": report.get("completed_step_duration_ms"),
        "completed_phase_duration_ms": report.get("completed_phase_duration_ms"),
        "completed_phase_counts": phase_counts,
        "attempts": attempts,
    }


def _format_timing_report(summary: dict[str, Any]) -> str:
    lines = [
        _format_duration_line("completed_step_duration_ms", summary.get("completed_step_duration_ms")),
    ]
    phase_durations = summary.get("completed_phase_duration_ms")
    if not isinstance(phase_durations, dict):
        phase_durations = {}
    phase_counts = summary.get("completed_phase_counts")
    if not isinstance(phase_counts, dict):
        phase_counts = {}
    preferred_phase_order = [
        "llm_generate",
        "recovery",
        "tool_transaction",
        "record_llm_turn",
        "advance_plan_item",
        "record_final_message",
    ]
    ordered_phases = [
        phase for phase in preferred_phase_order if phase in phase_durations
    ]
    ordered_phases.extend(
        phase for phase in sorted(phase_durations) if phase not in set(ordered_phases)
    )
    for phase in ordered_phases:
        lines.append(_format_duration_line(phase, phase_durations.get(phase), phase_counts.get(phase)))

    lines.append("")
    attempts = summary.get("attempts")
    if isinstance(attempts, list):
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            step_index = attempt.get("step_index")
            attempt_no = attempt.get("attempt_no")
            status = str(attempt.get("status"))
            duration = _format_ms(attempt.get("duration_ms"))
            lines.append(f"step {step_index} attempt {attempt_no}: {status:<12} {duration:>12} ms")
    return "\n".join(lines) + "\n"


def _format_duration_line(label: str, value: Any, count: Any = None) -> str:
    suffix = f"  count={count}" if isinstance(count, int) else ""
    return f"{label:<28}: {_format_ms(value):>12} ms{suffix}"


def _format_ms(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}"
    return "n/a"


def _print_child_output(label: str, completed: subprocess.CompletedProcess[str]) -> None:
    print(f"--- {label} stdout ---")
    print(completed.stdout)
    print(f"--- {label} stderr ---")
    print(completed.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the mock RAEF agent across a crash/restart boundary.")
    parser.add_argument("--run-id")
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME_DIR))
    parser.add_argument("--target-store-path", default="")
    parser.add_argument("--soft-log-path")
    parser.add_argument("--crash-step", type=int, default=0)
    parser.add_argument("--crash-phase", default="after_tool_transaction")
    parser.add_argument("--output-path")
    parser.add_argument("--timing-output-path")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--simulate-ambiguous-write", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-crash", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.child:
        if not args.run_id:
            raise SystemExit("--run-id is required in child mode")
        if not args.soft_log_path:
            raise SystemExit("--soft-log-path is required in child mode")
        if not args.target_store_path:
            raise SystemExit("--target-store-path is required in child mode")
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
