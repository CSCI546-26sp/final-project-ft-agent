# REAF - Reliable Agent Execution Framework

A Reliable Agent Execution Framework.

## Scope

This repo includes the following modules:
- transaction manager
- logging service / write-ahead log
- recovery service
- verifier / commit-check path

## Layout

- `src/raef/`: Python package
- `docker/`: development container files
- `tests/`: tests
- `data/`: local development data

Recovery
pulse_monitor.py
state transition graph
** verifier/recovery path

Perf
    evaluation spans are stored in the runtime SQLite database as source of truth
    each agent step is recorded as a step_total span with attempt_no
    unfinished spans are reported as interrupted, which supports crash/restart tests
    child phases currently include:
        llm_generate
        record_llm_turn
        tool_transaction
        recovery
        advance_plan_item
        record_final_message

    Example:
        evaluator = raef.EvaluationRecorder(logging_service)
        with evaluator.time_step(run_id=run_id, step_index=0, plan_item_id="step_0") as step:
            with evaluator.time_phase(phase="llm_generate", parent_step=step):
                response = agent.generate_turn(request)
        report = evaluator.build_report(run_id)

report writing
