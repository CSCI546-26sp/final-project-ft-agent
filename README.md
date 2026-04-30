# RAEF - Reliable Agent Execution Framework

RAEF is a small Python framework for making agent tool execution durable across crashes, restarts, ambiguous writes, and replay. It gives agent developers a log-first runtime, deterministic tool execution IDs, recovery checkpoints, and evaluation spans that survive process failure.

The current codebase is intentionally local-first: SQLite for runtime state, JSON soft logs for observability, and mock target services for repeatable crash/recovery demos.

## What Is In This Repo

- `src/raef/`: the Python package.
- `src/raef/logging_service.py`: the main durable runtime facade. It owns run setup, planner state, context messages, external tool result records, checkpoints, and soft JSON observability.
- `src/raef/txn_manager.py`: log-before-send tool execution. It creates stable execution IDs, records tool intent before dispatch, reuses completed results on replay, and marks ambiguous writes for recovery.
- `src/raef/recovery/`: recovery helpers and coordinators for resolving pending or ambiguous external executions.
- `src/raef/evaluation.py`: durable timing spans for agent steps and phases. Open spans are reported as interrupted after a crash.
- `src/raef/tools/`: local mock agent, mock target service, crash simulator, target CLI/MCP helpers, and real LLM adapter experiments.
- `src/raef/adapters/`: integration helpers, including decorators and LangChain wrapping utilities.
- `example/`: runnable demos and experiments.
- `tests/`: pytest coverage for the core runtime, WAL, recovery, verifier, mock tools, and evaluation reports.
- `data/`: local runtime output. Demo runs create SQLite databases, JSON soft logs, target-store files, and timing reports here.

## Setup

Requires Python 3.12 or newer.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
```

If you do not create a virtualenv, use your system Python with:

```bash
python -m pip install -e '.[dev]'
```

For examples that call OpenRouter rather than the mock replay path, create a `.env` or export the relevant API key before running those scripts. The crash demo below uses only local mock infrastructure.

## Run The Crash/Recovery Demo

The main local demo is:

```bash
python example/crash_recovery_e2e.py --clean
```

What it does:

1. Creates a synthetic soft log for a ticket-booking task.
2. Starts a mock agent process.
3. Prints the mock LLM output as it is generated.
4. Executes a write against the local mock target.
5. Injects a simulated crash after the tool transaction.
6. Restarts the agent with the same `run_id`.
7. Replays/reuses durable state and completes the run.
8. Writes an evaluation summary and timing report.

Useful outputs:

- `data/openrouter_mock_crash_e2e/runtime.sqlite`: durable runtime store.
- `data/openrouter_mock_crash_e2e/synthetic_soft_log.json`: generated input soft log.
- `data/openrouter_mock_crash_e2e/openrouter_mock_target.json`: mock target state.
- `data/openrouter_mock_crash_e2e/openrouter_mock_inference.jsonl`: request/response trace for the mock LLM.
- `data/openrouter_mock_crash_e2e/evaluation_summary.json`: full recovery/evaluation report.
- `data/openrouter_mock_crash_e2e/evaluation_timing.txt`: compact timing report.

You can change the injected failure point:

```bash
python example/crash_recovery_e2e.py --clean --crash-step 0 --crash-phase after_tool_transaction
```

Common crash phases used by the demo include:

- `after_step_started`
- `before_agent_turn`
- `after_agent_turn`
- `after_record_llm_turn`
- `before_tool_transaction`
- `after_tool_transaction`
- `after_recovery`
- `after_advance_plan_item`
- `after_record_final_message`

To simulate an ambiguous write response instead of only a hard crash:

```bash
python example/crash_recovery_e2e.py --clean --simulate-ambiguous-write
```

## Other Examples

- `python example/sample_agent.py`: basic local scripted mock-agent flow.
- `python example/sample_agent_openrouter_mock.py`: replay an OpenRouter soft log through local mock infrastructure.
- `python example/sample_agent_openrouter.py`: model-driven OpenRouter flow against the local mock target.
- `python example/openrouter_crash_recovery_e2e.py`: crash/recovery flow for the OpenRouter-backed path.
- `python example/langchain_agent.py`: LangChain-style integration experiment.

Some OpenRouter examples require environment variables and network access; the mock examples do not.

## Run Tests

Run the full suite:

```bash
pytest
```

Run a focused test file:

```bash
pytest tests/test_recovery.py
pytest tests/evaluation_test.py
```

Run a syntax check for the demo files:

```bash
python -m py_compile example/crash_recovery_e2e.py example/sample_agent_openrouter_mock.py
```

## API Shape For Agent Developers

Most agent integrations use four pieces:

- `LoggingService`: starts or resumes a run and durably records planner/context/tool state.
- `TransactionManager`: wraps tool calls with log-before-send semantics.
- `ToolAdapterProtocol`: small adapter interface for invoking your tool.
- `EvaluationRecorder`: records durable step and phase timing spans.

Minimal pattern:

```python
from pathlib import Path

import raef


def my_tool(arguments: dict) -> dict:
    return {"ok": True, "echo": arguments}


def run_agent_step() -> None:
    run_id = "demo-run-1"
    logging_service = raef.LoggingService.with_data_root(
        Path("./data/my_agent_runtime"),
        checkpoint_every_n_events=4,
    )
    txn_manager = raef.TransactionManager(logging_service)
    evaluator = raef.EvaluationRecorder(logging_service)

    logging_service.start_run(
        run_id=run_id,
        initial_messages=[{"role": "user", "content": "book a ticket"}],
        plan_source_text="1. Book the selected flight",
        plan_items=[{"title": "Book the selected flight"}],
        force_reset=True,
    )

    with evaluator.time_step(run_id=run_id, step_index=0, plan_item_id="step_0") as step:
        with evaluator.time_phase(phase="llm_generate", parent_step=step):
            llm_output = '{"kind": "tool_call"}'

        logging_service.record_llm_turn(
            run_id=run_id,
            plan_item_id="step_0",
            llm_output=llm_output,
            assistant_message="Calling my_tool",
            assistant_meta={"model_name": "my-model"},
        )

        with evaluator.time_phase(phase="tool_transaction", parent_step=step):
            result = txn_manager.execute_callable(
                run_id=run_id,
                plan_item_id="step_0",
                tool_name="my_tool",
                request_payload={"flight_no": "RA512"},
                operation_type="WRITE",
                tool_fn=my_tool,
                idempotency_supported=True,
            )

        logging_service.record_context_message(
            run_id=run_id,
            role="tool",
            content=str(result.response_payload),
            tool_call_id=result.execution_id,
            name="my_tool",
        )
        logging_service.advance_plan_item(
            run_id=run_id,
            plan_item_id="step_0",
            new_status="done",
        )

    report = evaluator.build_report(run_id)
    print(report)
```

For object-style tools, implement `ToolAdapterProtocol`:

```python
class MyToolAdapter:
    def invoke(
        self,
        *,
        tool_name: str,
        request_payload: dict,
        execution_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        return call_remote_service(
            tool_name=tool_name,
            payload=request_payload,
            idempotency_key=execution_id,
            timeout_s=timeout_s,
        )
```

Then call:

```python
txn_manager.execute_tool(
    run_id=run_id,
    plan_item_id="step_0",
    tool_name="remote_write",
    request_payload={"key": "orders/RA512"},
    operation_type="WRITE",
    adapter=MyToolAdapter(),
    idempotency_supported=True,
)
```

## Decorator Helpers

RAEF also exposes lightweight decorators:

```python
import raef


@raef.with_logging_service(data_root="./data/my_runtime", checkpoint_every_n_events=4)
def run_agent(*, run_id: str, logging_service: raef.LoggingService) -> None:
    ...
```

Use `raef.ensure_run_started(...)` when you want a wrapper to create the default run context if it does not already exist.

## Evaluation And Crash Reports

Evaluation spans are stored in the runtime SQLite database as source of truth. Each agent step is recorded as a `step_total` span with an `attempt_no`. If a process crashes mid-step, the unfinished span remains open and `build_evaluation_report(...)` reports it as `interrupted`.

Common phase names in the examples:

- `llm_generate`
- `record_llm_turn`
- `tool_transaction`
- `recovery`
- `advance_plan_item`
- `record_final_message`

Example:

```python
evaluator = raef.EvaluationRecorder(logging_service)

with evaluator.time_step(run_id=run_id, step_index=0, plan_item_id="step_0") as step:
    with evaluator.time_phase(phase="llm_generate", parent_step=step):
        response = agent.generate_turn(request)

report = evaluator.build_report(run_id)
```

## Development Notes

- Runtime files under `data/` are local artifacts and can be regenerated.
- The framework favors deterministic IDs for replay-safe execution. See `raef.build_execution_id(...)`.
- Write tools should pass `idempotency_supported=True` when the target service can accept the execution ID as an idempotency key.
- Ambiguous writes should raise `raef.AmbiguousToolError`; the transaction manager will mark them `pending_recovery` for later verification or handoff.
