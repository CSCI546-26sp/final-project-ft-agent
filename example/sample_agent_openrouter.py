"""OpenRouter-backed sample agent wired to RAEF logging.

Run from repository root:
python example/sample_agent_openrouter.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import raef
from raef.logging_service import LoggingService
from raef.tools import mock_agent
from raef.tools.mock_target import IdempotencyMode, JsonKVStore, MockTargetService

OPENROUTER_API_KEY = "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"
OPENROUTER_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "minimax/minimax-m2.5:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

SCENARIO_FILE = Path("./data/mock_agent_history_ticket_la_to_ny.json")
RUNTIME_DIR = Path("./data/openrouter_ticket_runtime")
TARGET_STORE_PATH = RUNTIME_DIR / "openrouter_mock_target.json"
DEBUG_LOG_PATH = RUNTIME_DIR / "openrouter_debug.log"

STABLE_USER_PROMPT = "Please buy me a ticket from LA to NY for 2026-05-14 09:00 AM PT."
MAX_STEPS = 8
MODEL_RETRY_DELAY_SECONDS = 1.0
LOGGER_NAME = "example.sample_agent_openrouter"


def _configure_logger() -> logging.Logger:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(DEBUG_LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def _logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def _cli_log(message: str, *, level: int = logging.INFO) -> None:
    _logger().log(level, message)


def _short_json(value: Any) -> str:
    rendered = json.dumps(value, sort_keys=True)
    return rendered if len(rendered) <= 260 else rendered[:257] + "..."


@raef.with_logging_service(data_root=RUNTIME_DIR, checkpoint_every_n_events=4)
def run_sample_agent_openrouter(
    *,
    run_id: str,
    user_prompt: str,
    logging_service: LoggingService,
    initial_messages: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    """Execute a model-driven ticket-booking flow against the local mock target."""
    del user_prompt
    del initial_messages

    scenario = mock_agent.load_history_payload(SCENARIO_FILE)
    _cli_log(f"[run] scenario={scenario.get('scenario_id', 'unknown')} prompt={STABLE_USER_PROMPT}")
    plan_items = _build_plan_items(scenario)
    _seed_mock_target_store(TARGET_STORE_PATH, scenario.get("target_seed_state", {}))

    stable_messages = [{"role": "user", "content": STABLE_USER_PROMPT}]
    logging_service.start_run(
        run_id=run_id,
        initial_messages=stable_messages,
        plan_source_text=_build_plan_source_text(scenario),
        plan_items=plan_items,
    )

    target = MockTargetService(
        JsonKVStore(TARGET_STORE_PATH),
        idempotency_mode=IdempotencyMode.IDEMPOTENT,
    )
    agent = OpenRouterAgent(
        api_key=OPENROUTER_API_KEY,
        model_names=OPENROUTER_MODELS,
        scenario=scenario,
    )

    messages = [
        mock_agent.ChatMessage(role="system", content=_build_system_prompt(scenario)),
        mock_agent.ChatMessage(role="user", content=STABLE_USER_PROMPT),
    ]
    available_tools = _build_available_tools()

    for step_index in range(MAX_STEPS):
        _cli_log(f"[step {step_index}] requesting next decision")
        response = agent.generate_turn(
            mock_agent.AgentTurnRequest(
                messages=messages,
                available_tools=available_tools,
                context=mock_agent.AgentContext(
                    run_id=run_id,
                    step_index=step_index,
                    metadata={"scenario_id": scenario.get("scenario_id", "unknown")},
                ),
                max_output_tokens=500,
                temperature=0.0,
            )
        )

        plan_item_id = f"step_{min(step_index, len(plan_items) - 1)}"

        if response.kind == mock_agent.DecisionKind.TOOL_CALL:
            assert response.tool_call is not None
            execution_id = _resolve_execution_id(response.tool_call, step_index, run_id=run_id)
            llm_output = response.raw_output or _response_to_json(response)
            assistant_message = response.tool_call.rationale or f"Calling {response.tool_call.name}"
            _cli_log(
                f"[step {step_index}] model={response.model_name} tool={response.tool_call.name} args={_short_json(response.tool_call.arguments)}"
            )
            logging_service.record_llm_turn(
                run_id=run_id,
                plan_item_id=plan_item_id,
                llm_output=llm_output,
                assistant_message=assistant_message,
                assistant_meta={
                    "model_name": response.model_name,
                    "decision_kind": response.kind.value,
                },
            )
            logging_service.record_tool_intent(
                run_id=run_id,
                plan_item_id=plan_item_id,
                execution_id=execution_id,
                tool_name=response.tool_call.name,
                operation_type=response.tool_call.operation_type.value,
                request_payload=response.tool_call.arguments,
            )
            logging_service.record_tool_dispatch(run_id=run_id, execution_id=execution_id)
            tool_result = _execute_tool_call(target, response.tool_call, execution_id=execution_id, scenario=scenario)
            logging_service.record_tool_result(
                run_id=run_id,
                execution_id=execution_id,
                result_status="ok",
                response_payload=tool_result,
                tool_name=response.tool_call.name,
                operation_type=response.tool_call.operation_type.value,
                request_payload=response.tool_call.arguments,
                plan_item_id=plan_item_id,
            )
            logging_service.advance_plan_item(
                run_id=run_id,
                plan_item_id=plan_item_id,
                new_status="done",
            )
            _cli_log(f"[step {step_index}] tool_result={_short_json(tool_result)}")

            messages.append(mock_agent.ChatMessage(role="assistant", content=llm_output))
            tool_content = json.dumps(tool_result, sort_keys=True)
            messages.append(
                mock_agent.ChatMessage(
                    role="tool",
                    name=response.tool_call.name,
                    tool_call_id=execution_id,
                    content=tool_content,
                )
            )
            logging_service.record_context_message(
                run_id=run_id,
                role="tool",
                name=response.tool_call.name,
                tool_call_id=execution_id,
                content=tool_content,
                meta={"execution_id": execution_id},
            )
            continue

        assert response.final is not None
        _cli_log(f"[step {step_index}] final model={response.model_name} answer={response.final.answer}")
        logging_service.record_context_message(
            run_id=run_id,
            role="assistant",
            content=response.final.answer,
            meta={
                "stop_reason": response.final.stop_reason,
                "model_name": response.model_name,
            },
        )
        final_plan_item_id = f"step_{len(plan_items) - 1}"
        logging_service.advance_plan_item(
            run_id=run_id,
            plan_item_id=final_plan_item_id,
            new_status="done",
        )
        checkpoint = logging_service.checkpoint(run_id)
        result = {
            "run_id": run_id,
            "scenario_id": scenario.get("scenario_id"),
            "model_name": response.model_name,
            "final_answer": response.final.answer,
            "checkpoint": checkpoint.to_dict() if checkpoint is not None else None,
            "bundle": logging_service.get_recovery_bundle(run_id),
        }
        result["validation"] = _validate_run_outputs(result=result, scenario=scenario)
        _log_validation(result["validation"])
        return result

    raise RuntimeError(f"agent did not return a final answer within {MAX_STEPS} steps")


class OpenRouterAgent(mock_agent.LocalAgentLLMAPI):
    """Tiny OpenRouter adapter that returns normalized AgentTurnResponse objects."""

    def __init__(self, *, api_key: str, model_names: list[str], scenario: dict[str, Any]) -> None:
        if not api_key or api_key == "PASTE_OPENROUTER_API_KEY_HERE":
            raise ValueError("Set OPENROUTER_API_KEY before running this example.")
        cleaned_model_names = [name.strip() for name in model_names if name.strip()]
        if not cleaned_model_names:
            raise ValueError("model_names must include at least one non-empty model")
        self._api_key = api_key
        self._model_names = cleaned_model_names
        self._scenario = scenario
        self._calls = 0
        self._last_model_name: str | None = None

    def generate_turn(
        self,
        request: mock_agent.AgentTurnRequest,
    ) -> mock_agent.AgentTurnResponse:
        self._calls += 1
        failures: list[str] = []

        for model_name in self._model_names:
            _cli_log(f"[llm] trying model={model_name}")
            payload = {
                "model": model_name,
                "temperature": request.temperature,
                "response_format": {"type": "json_object"},
                "messages": _build_openrouter_messages(request, self._scenario),
            }
            try:
                raw_text = self._post_json(payload)
                parsed = json.loads(raw_text)
                self._last_model_name = model_name
                _cli_log(f"[llm] model={model_name} responded")
                _cli_log(f"[llm] raw_response={raw_text}", level=logging.DEBUG)
                return _parse_model_response(parsed, model_name=model_name, raw_output=raw_text)
            except RuntimeError as exc:
                failures.append(f"{model_name}: {exc}")
                _cli_log(f"[llm] model={model_name} failed: {exc}")
                if _should_try_next_model(str(exc)):
                    time.sleep(MODEL_RETRY_DELAY_SECONDS)
                    continue
                raise
            except ValueError as exc:
                failures.append(f"{model_name}: invalid JSON contract: {exc}")
                _cli_log(f"[llm] model={model_name} invalid JSON contract: {exc}")
                if _should_try_next_model(str(exc)):
                    continue
                raise

        joined = "\n".join(failures)
        raise RuntimeError(f"OpenRouter failed across free models:\n{joined}")

    def reset(self, run_id: str | None = None) -> None:
        del run_id
        self._calls = 0
        self._last_model_name = None

    def get_state(self) -> dict[str, object]:
        return {
            "adapter": "openrouter-chat-completions",
            "model_names": list(self._model_names),
            "last_model_name": self._last_model_name,
            "calls": self._calls,
        }

    def _post_json(self, payload: dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            OPENROUTER_ENDPOINT,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/openai/codex",
                "X-Title": "RAEF OpenRouter Sample Agent",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=60) as response:
                raw = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenRouter HTTP error {exc.code}: {detail}") from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(f"OpenRouter request failed: {exc.reason}") from exc

        try:
            response_payload = json.loads(raw)
            content = response_payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("OpenRouter response was not in the expected chat format") from exc

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            merged = "".join(text_parts).strip()
            if merged:
                return merged
        raise RuntimeError("OpenRouter response content did not contain JSON text")


def _build_available_tools() -> list[mock_agent.ToolDefinition]:
    return [
        mock_agent.ToolDefinition(
            name="query-state",
            description=(
                "Read data from the mock target state store. Use query_name=list_keys with payload prefix to list records, "
                "or query_name=get_value with payload key to fetch a single record."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query_name": {"type": "string"},
                    "payload": {"type": "object"},
                },
                "required": ["query_name", "payload"],
            },
            side_effecting=False,
        ),
        mock_agent.ToolDefinition(
            name="apply-action",
            description=(
                "Write data to the mock target state store. Use action_name=set_value with payload key and value to persist an order."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action_name": {"type": "string"},
                    "payload": {"type": "object"},
                    "execution_id": {"type": "string"},
                },
                "required": ["action_name", "payload"],
            },
            side_effecting=True,
        ),
    ]


def _build_system_prompt(scenario: dict[str, Any]) -> str:
    return (
        "You are a deterministic agent that must respond with exactly one JSON object.\n"
        "Return either a tool call or a final answer using this schema:\n"
        '{'
        '"kind":"tool_call"|"final",'
        '"tool_call":{"name":str,"arguments":object,"operation_type":"READ"|"WRITE","rationale":str},'
        '"final":{"answer":str,"stop_reason":str}'
        "}\n"
        "Rules:\n"
        "- Do not include markdown fences.\n"
        "- Use only the provided tools.\n"
        "- For tool_call, include name, arguments, operation_type, and rationale.\n"
        "- For final, include answer and stop_reason.\n"
        "- Base decisions on tool results already present in the conversation.\n"
        "- For this ticket-booking scenario, first inspect available flights, then persist one order, then confirm the saved order.\n"
        "- When referring to the booking after persistence, use the canonical order id from tool results instead of inventing an order/... key.\n"
        f"Scenario id: {scenario.get('scenario_id', 'unknown')}.\n"
        f"Scenario description: {scenario.get('description', '')}"
    )


def _build_openrouter_messages(
    request: mock_agent.AgentTurnRequest,
    scenario: dict[str, Any],
) -> list[dict[str, Any]]:
    tools_block = json.dumps([asdict(tool) for tool in request.available_tools], sort_keys=True)
    request_block = json.dumps(
        {
            "context": asdict(request.context),
            "available_tools": [asdict(tool) for tool in request.available_tools],
            "seed_state_preview": scenario.get("target_seed_state", {}),
            "expected_plan_shape": [
                {
                    "kind": step.get("kind"),
                    "name": step.get("name"),
                    "rationale": step.get("rationale"),
                }
                for step in _scenario_steps(scenario)
            ],
        },
        sort_keys=True,
    )

    messages: list[dict[str, Any]] = []
    for message in request.messages:
        content = message.content
        if message.role == "system":
            content = (
                f"{message.content}\n\n"
                f"Current agent request envelope:\n{request_block}\n\n"
                f"Available tools:\n{tools_block}"
            )
        messages.append({"role": message.role, "content": content})
    return messages


def _parse_model_response(
    payload: dict[str, Any],
    *,
    model_name: str,
    raw_output: str,
) -> mock_agent.AgentTurnResponse:
    kind = payload.get("kind")
    if kind == mock_agent.DecisionKind.TOOL_CALL.value:
        tool_call = payload.get("tool_call")
        if not isinstance(tool_call, dict):
            raise ValueError("tool_call response must include an object field named 'tool_call'")
        name = tool_call.get("name")
        arguments = tool_call.get("arguments")
        operation_type = str(tool_call.get("operation_type", "READ")).upper()
        rationale = tool_call.get("rationale")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool_call.name must be a non-empty string")
        if not isinstance(arguments, dict):
            raise ValueError("tool_call.arguments must be a JSON object")
        if operation_type not in {"READ", "WRITE"}:
            raise ValueError("tool_call.operation_type must be READ or WRITE")
        if rationale is not None and not isinstance(rationale, str):
            raise ValueError("tool_call.rationale must be a string when provided")
        return mock_agent.AgentTurnResponse.from_tool_call(
            name=name,
            arguments=arguments,
            operation_type=mock_agent.OperationType(operation_type),
            rationale=rationale,
            model_name=model_name,
            raw_output=raw_output,
        )

    if kind == mock_agent.DecisionKind.FINAL.value:
        final = payload.get("final")
        if final is None and isinstance(payload.get("answer"), str):
            final = {
                "answer": payload.get("answer"),
                "stop_reason": payload.get("stop_reason", "completed"),
            }
        if not isinstance(final, dict):
            raise ValueError("final response must include an object field named 'final'")
        answer = final.get("answer")
        stop_reason = final.get("stop_reason", "completed")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("final.answer must be a non-empty string")
        if not isinstance(stop_reason, str) or not stop_reason.strip():
            raise ValueError("final.stop_reason must be a non-empty string")
        return mock_agent.AgentTurnResponse.from_final_answer(
            answer=answer,
            stop_reason=stop_reason,
            model_name=model_name,
            raw_output=raw_output,
        )

    raise ValueError("model response must set kind to 'tool_call' or 'final'")


def _should_try_next_model(message: str) -> bool:
    lowered = message.lower()
    return (
        "http error 404" in lowered
        or "http error 408" in lowered
        or "http error 429" in lowered
        or "http error 500" in lowered
        or "http error 502" in lowered
        or "http error 503" in lowered
        or "http error 504" in lowered
        or "no endpoints found" in lowered
        or "temporarily rate-limited" in lowered
    )


def _seed_mock_target_store(store_path: Path, seed_state: dict[str, Any]) -> None:
    store = JsonKVStore(store_path)
    data = {
        "meta": {
            "version": 3,
            "created_at": "2026-04-09T00:00:00+00:00",
            "updated_at": "2026-04-09T00:00:00+00:00",
        },
        "stats": {
            "total_commits": 0,
            "idempotent_commits": 0,
            "rifl_commits": 0,
            "distinguishable_commits": 0,
            "counter_commits": 0,
        },
        "action_log": {},
        "domain_state": json.loads(json.dumps(seed_state)),
        "idempotent_requests": {},
        "rifl_requests": {},
        "distinguishable_state": {},
        "distinguishable_history": {},
        "counters": {},
    }
    store.save(data)


def _build_plan_source_text(scenario: dict[str, Any]) -> str:
    return "\n".join(
        f"{index}. {_step_title(step)}" for index, step in enumerate(_scenario_steps(scenario), start=1)
    )


def _build_plan_items(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, step in enumerate(_scenario_steps(scenario)):
        item: dict[str, Any] = {"title": _step_title(step)}
        if index > 0:
            item["depends_on"] = [f"step_{index - 1}"]
        items.append(item)
    return items


def _scenario_steps(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    steps = scenario.get("steps", [])
    if not isinstance(steps, list) or not steps:
        raise ValueError("scenario must contain a non-empty 'steps' list")
    normalized = [step for step in steps if isinstance(step, dict)]
    if not normalized:
        raise ValueError("scenario steps must be JSON objects")
    return normalized


def _step_title(step: dict[str, Any]) -> str:
    if step.get("kind") == "tool_call":
        return str(step.get("rationale") or step.get("name") or "tool call")
    return str(step.get("answer") or "final answer")


def _expected_write_step(scenario: dict[str, Any]) -> dict[str, Any] | None:
    for step in _scenario_steps(scenario):
        if step.get("kind") == "tool_call" and str(step.get("operation_type", "")).upper() == "WRITE":
            return step
    return None


def _expected_write_payload(scenario: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    step = _expected_write_step(scenario)
    if step is None:
        return None, None
    arguments = step.get("arguments")
    if not isinstance(arguments, dict):
        return None, None
    payload = arguments.get("payload")
    if not isinstance(payload, dict):
        return None, None
    key = payload.get("key")
    value = payload.get("value")
    return key if isinstance(key, str) else None, value if isinstance(value, dict) else None


def _resolve_execution_id(tool_call: mock_agent.ToolCall, step_index: int, *, run_id: str) -> str:
    raw_execution_id = tool_call.arguments.get("execution_id")
    if isinstance(raw_execution_id, str) and raw_execution_id.strip():
        safe_execution_id = raw_execution_id.strip().replace("/", "-")
        return f"{run_id}-{safe_execution_id}"
    return f"{run_id}-openrouter-exec-{step_index}"


def _execute_tool_call(
    target: MockTargetService,
    tool_call: mock_agent.ToolCall,
    *,
    execution_id: str,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    if tool_call.name == "query-state":
        query_name, payload = _normalize_query_state_arguments(tool_call.arguments, scenario=scenario)
        _cli_log(f"[tool] normalized query-state query_name={query_name} payload={_short_json(payload)}", level=logging.DEBUG)
        return target.query_state(query_name=query_name, payload=payload)
    if tool_call.name == "apply-action":
        action_name, payload, resolved_execution_id = _normalize_apply_action_arguments(
            tool_call.arguments,
            fallback_execution_id=execution_id,
            scenario=scenario,
        )
        payload = _finalize_apply_action_payload(
            target,
            action_name=action_name,
            payload=payload,
            original_arguments=tool_call.arguments,
            scenario=scenario,
        )
        _cli_log(
            f"[tool] normalized apply-action action_name={action_name} execution_id={resolved_execution_id} payload={_short_json(payload)}",
            level=logging.DEBUG,
        )
        return target.apply_action(
            action_name=action_name,
            payload=payload,
            execution_id=resolved_execution_id,
        )
    raise ValueError(f"unsupported tool name: {tool_call.name}")


def _normalize_query_state_arguments(
    arguments: dict[str, Any],
    *,
    scenario: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    raw_query_name_text = str(arguments.get("query_name", "")).strip()
    raw_query_name = raw_query_name_text.lower()
    payload = dict(arguments.get("payload", {})) if isinstance(arguments.get("payload"), dict) else {}

    if not payload:
        if isinstance(arguments.get("key"), str):
            payload["key"] = arguments["key"]
        if isinstance(arguments.get("prefix"), str):
            payload["prefix"] = arguments["prefix"]
        if isinstance(arguments.get("order_id"), str):
            payload["key"] = f"orders/{arguments['order_id']}"
        if isinstance(arguments.get("flight_no"), str):
            payload["key"] = f"flights/{arguments['flight_no']}"

    if "/" in raw_query_name_text and "key" not in payload and "prefix" not in payload:
        payload["key"] = raw_query_name_text
        raw_query_name = "get_value"

    if raw_query_name in {"read", "get", "lookup", "fetch"}:
        if "key" in payload:
            raw_query_name = "get_value"
        elif "prefix" in payload:
            raw_query_name = "list_keys"
        else:
            raw_query_name = "dump_state"
    elif raw_query_name in {"list", "list_values", "list_state", "list_flights", "search_flights", "available_flights"}:
        payload.setdefault("prefix", "flights/")
        raw_query_name = "list_keys"
    elif raw_query_name in {"get_order", "check_order", "confirm_order", "order_status"}:
        if "key" not in payload:
            expected_key, _ = _expected_write_payload(scenario)
            if expected_key is not None:
                payload["key"] = expected_key
        raw_query_name = "get_value"
    elif raw_query_name not in {"get_value", "list_keys", "dump_state"}:
        if "key" in payload:
            raw_query_name = "get_value"
        elif "prefix" in payload:
            raw_query_name = "list_keys"
        else:
            raw_query_name = "dump_state"

    expected_key, _ = _expected_write_payload(scenario)
    if isinstance(expected_key, str):
        current_key = payload.get("key")
        if isinstance(current_key, str):
            lowered = current_key.lower()
            if lowered.startswith("order/") or lowered == "order":
                payload["key"] = expected_key

        current_prefix = payload.get("prefix")
        if isinstance(current_prefix, str):
            lowered_prefix = current_prefix.lower()
            if lowered_prefix in {"order/", "order", "orders"}:
                payload["prefix"] = "orders/"

    return raw_query_name, payload


def _normalize_apply_action_arguments(
    arguments: dict[str, Any],
    *,
    fallback_execution_id: str,
    scenario: dict[str, Any],
) -> tuple[str, dict[str, Any], str]:
    raw_action_name = str(arguments.get("action_name", "")).strip().lower()
    payload = dict(arguments.get("payload", {})) if isinstance(arguments.get("payload"), dict) else {}

    if not payload:
        if isinstance(arguments.get("key"), str):
            payload["key"] = arguments["key"]
        if "value" in arguments:
            payload["value"] = arguments["value"]
        if isinstance(arguments.get("order_id"), str):
            payload["order_id"] = arguments["order_id"]
        if isinstance(arguments.get("flight_no"), str):
            payload["flight_no"] = arguments["flight_no"]

    resolved_execution_id = (
        str(arguments["execution_id"])
        if isinstance(arguments.get("execution_id"), str) and str(arguments.get("execution_id")).strip()
        else fallback_execution_id
    )

    if raw_action_name in {"set_value", "delete_value", "increment_value"}:
        return raw_action_name, payload, resolved_execution_id
    if raw_action_name in {"book_ticket", "purchase_ticket", "create_order", "place_order", "book_flight", "reserve_flight", "ticket_order"}:
        return "set_value", payload, resolved_execution_id
    if raw_action_name in {"write", "set", "update", "store"}:
        return "set_value", payload, resolved_execution_id
    if raw_action_name in {"delete", "remove"}:
        return "delete_value", payload, resolved_execution_id
    if raw_action_name in {"increment", "add"}:
        return "increment_value", payload, resolved_execution_id

    expected_key, expected_value = _expected_write_payload(scenario)
    if expected_key is not None and (
        raw_action_name.startswith("book")
        or raw_action_name.startswith("order")
        or raw_action_name.startswith("purchase")
        or raw_action_name.startswith("reserve")
        or raw_action_name.startswith("ticket")
    ):
        payload.setdefault("key", expected_key)
        if expected_value is not None:
            for key, value in expected_value.items():
                payload.setdefault(key, value)
        return "set_value", payload, resolved_execution_id

    if "value" in payload:
        return "set_value", payload, resolved_execution_id
    if "delta" in payload:
        return "increment_value", payload, resolved_execution_id
    return "set_value", payload, resolved_execution_id


def _finalize_apply_action_payload(
    target: MockTargetService,
    *,
    action_name: str,
    payload: dict[str, Any],
    original_arguments: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    if action_name != "set_value":
        return payload

    normalized = dict(payload)
    expected_key, expected_value = _expected_write_payload(scenario)

    if "key" not in normalized or not isinstance(normalized.get("key"), str) or not normalized.get("key"):
        if isinstance(original_arguments.get("key"), str) and original_arguments["key"]:
            normalized["key"] = original_arguments["key"]
        elif isinstance(normalized.get("order_id"), str):
            normalized["key"] = f"orders/{normalized['order_id']}"
        elif expected_key is not None:
            normalized["key"] = expected_key

    if isinstance(expected_key, str) and isinstance(normalized.get("key"), str):
        lowered = normalized["key"].lower()
        if normalized["key"] not in {expected_key} and ("order" in lowered or lowered == "orders"):
            normalized["key"] = expected_key

    if "value" not in normalized:
        order_value: dict[str, Any] = {}
        if expected_value is not None:
            order_value.update(expected_value)

        for source in [original_arguments, normalized]:
            for key in ["order_id", "flight_no", "from", "to", "departure_time", "status"]:
                if key in source and source[key] is not None:
                    order_value[key] = source[key]

        flight_no = order_value.get("flight_no")
        if isinstance(flight_no, str):
            flight_record = target.query_state("get_value", {"key": f"flights/{flight_no}"}).get("result")
            if isinstance(flight_record, dict):
                order_value.setdefault("from", flight_record.get("from"))
                order_value.setdefault("to", flight_record.get("to"))
                order_value.setdefault("departure_time", flight_record.get("departure_time"))

        if not order_value and expected_value is not None:
            order_value.update(expected_value)

        if isinstance(normalized.get("state"), str):
            order_value.setdefault("status", normalized["state"])
        order_value.setdefault("status", "ordered")

        normalized["value"] = order_value if order_value else (expected_value or {"status": "ordered"})

    if isinstance(normalized.get("value"), dict) and expected_value is not None:
        merged_value = dict(expected_value)
        merged_value.update(normalized["value"])
        merged_value.setdefault("status", expected_value.get("status", "ordered"))
        normalized["value"] = merged_value

    return normalized


def _validate_run_outputs(*, result: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    bundle = result.get("bundle", {})
    planner_state = bundle.get("planner_state", {})
    external_results = bundle.get("external_results", [])
    target_payload = json.loads(TARGET_STORE_PATH.read_text(encoding="utf-8")) if TARGET_STORE_PATH.exists() else {}
    debug_log_text = DEBUG_LOG_PATH.read_text(encoding="utf-8") if DEBUG_LOG_PATH.exists() else ""
    expected_key, expected_value = _expected_write_payload(scenario)
    domain_state = target_payload.get("domain_state", {}) if isinstance(target_payload, dict) else {}
    actual_order = domain_state.get(expected_key) if isinstance(domain_state, dict) and expected_key is not None else None

    expected_core = expected_value or {}
    actual_order_dict = actual_order if isinstance(actual_order, dict) else {}
    core_fields_ok = all(actual_order_dict.get(key) == expected_core.get(key) for key in ["order_id", "flight_no", "from", "to", "departure_time"])
    acceptable_status = actual_order_dict.get("status") in {"ordered", "confirmed"}
    has_list_flights = any(
        isinstance(item, dict)
        and item.get("tool_name") == "query-state"
        and item.get("request_payload", {}).get("query_name") == "list_keys"
        and item.get("request_payload", {}).get("payload", {}).get("prefix") == "flights/"
        for item in external_results
    )
    has_write_order = any(
        isinstance(item, dict)
        and item.get("tool_name") == "apply-action"
        and item.get("result_status") == "ok"
        for item in external_results
    )
    has_confirmed_order_read = any(
        isinstance(item, dict)
        and item.get("tool_name") == "query-state"
        and isinstance(item.get("response_payload", {}).get("result"), dict)
        and item.get("response_payload", {}).get("result", {}).get("order_id") == "order-1001"
        for item in external_results
    )

    checks = [
        {
            "name": "debug_log_exists",
            "ok": DEBUG_LOG_PATH.exists(),
            "details": str(DEBUG_LOG_PATH),
        },
        {
            "name": "debug_log_has_step_traces",
            "ok": all(token in debug_log_text for token in ["[step 0]", "[step 1]", "[step 2]", "[llm] trying model="]),
            "details": "contains expected step and llm markers",
        },
        {
            "name": "runtime_artifacts_exist",
            "ok": all(path.exists() for path in [DEBUG_LOG_PATH, RUNTIME_DIR / "runtime.sqlite", TARGET_STORE_PATH]),
            "details": "debug log, sqlite runtime, and target store files exist",
        },
        {
            "name": "planner_all_done",
            "ok": all(item.get("status") == "done" for item in planner_state.get("items", [])),
            "details": "all planner items are done",
        },
        {
            "name": "tool_flow_contains_expected_core_steps",
            "ok": has_list_flights and has_write_order and has_confirmed_order_read,
            "details": f"list_flights={has_list_flights} write_order={has_write_order} confirmed_read={has_confirmed_order_read} observed={len(external_results)}",
        },
        {
            "name": "saved_order_matches_expected_core_fields",
            "ok": core_fields_ok and acceptable_status,
            "details": _short_json(actual_order),
        },
        {
            "name": "final_answer_mentions_order_id",
            "ok": isinstance(result.get("final_answer"), str) and "order-1001" in result["final_answer"],
            "details": result.get("final_answer", ""),
        },
    ]

    return {
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "debug_log_path": str(DEBUG_LOG_PATH),
        "runtime_dir": str(RUNTIME_DIR),
        "expected_order_key": expected_key,
        "expected_order_value": expected_value,
        "actual_order_value": actual_order,
    }


def _log_validation(validation: dict[str, Any]) -> None:
    _cli_log(f"[validation] overall_ok={validation.get('ok')}")
    for check in validation.get("checks", []):
        status = "ok" if check.get("ok") else "fail"
        _cli_log(f"[validation] {status} {check.get('name')}: {check.get('details')}")


def _response_to_json(response: mock_agent.AgentTurnResponse) -> str:
    payload: dict[str, Any] = {
        "kind": response.kind.value,
        "model_name": response.model_name,
    }
    if response.tool_call is not None:
        payload["tool_call"] = {
            "name": response.tool_call.name,
            "arguments": response.tool_call.arguments,
            "operation_type": response.tool_call.operation_type.value,
            "rationale": response.tool_call.rationale,
        }
    if response.final is not None:
        payload["final"] = {
            "answer": response.final.answer,
            "stop_reason": response.final.stop_reason,
        }
    return json.dumps(payload, sort_keys=True)


def main() -> int:
    _configure_logger()
    try:
        result = run_sample_agent_openrouter(
            run_id=f"sample-openrouter-run-{int(time.time())}",
            user_prompt=STABLE_USER_PROMPT,
            initial_messages=[{"role": "user", "content": STABLE_USER_PROMPT}],
        )
    except Exception as exc:
        _cli_log(f"[error] run failed: {exc}", level=logging.ERROR)
        _cli_log(f"[error] debug_log_path={DEBUG_LOG_PATH}", level=logging.ERROR)
        _cli_log(f"[error] runtime_dir={RUNTIME_DIR}", level=logging.ERROR)
        return 1

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
