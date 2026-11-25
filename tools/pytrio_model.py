"""Bounded PyTRiO text completions for the local Harness smoke tests."""
from http.client import HTTPException, HTTPSConnection
import json
import os
import re
from time import monotonic


PYTRIO_MODEL = os.environ.get("PYTRIO_MODEL", "Qwen/Qwen3.5-4B")
PYTRIO_TIMEOUT_SECONDS = int(os.environ.get("PYTRIO_TIMEOUT_SECONDS", "300"))
GENERATION_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class PyTrioError(RuntimeError):
    """A provider failure that can be reported without printing the response body."""


def message_text(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        for part in content
    ):
        return "".join(part["text"] for part in content).strip()
    raise PyTrioError("This PyTRiO smoke test accepts text only")


class PyTrioDecision:
    model_name = PYTRIO_MODEL

    def __init__(self, api_key, *, request_limit=None):
        self._api_key = api_key
        self._request_limit = request_limit
        self.requests_sent = 0
        self.receipts = []

    @property
    def receipt(self):
        return self.receipts[-1] if self.receipts else None

    def complete(self, messages, *, max_tokens, temperature):
        if [message["role"] for message in messages] != ["system", "user"]:
            raise PyTrioError("This smoke test expects one system and one user message")
        prompt = "".join(
            f"<|im_start|>{message['role']}\n{message['content'].strip()}<|im_end|>\n"
            for message in messages
        ) + GENERATION_START
        return self._complete_text(prompt, max_tokens=max_tokens, temperature=temperature)

    def complete_pi(self, messages, tool, tool_call, *, max_tokens):
        first_turn = self.requests_sent == 0
        roles = ["system", "user"] if first_turn else ["system", "user", "assistant", "tool"]
        if [message["role"] for message in messages] != roles:
            raise PyTrioError("Unexpected message sequence in Pi's PyTRiO request")
        name = tool["function"]["name"]
        if first_turn:
            xml_call = f"<tool_call>\n<function={name}>\n</function>\n</tool_call>"
            # Pi appends its local working directory to the system message.
            system = message_text(messages[0]["content"]).partition("\n\n<cwd>\n")[0]
            user = message_text(messages[1]["content"])
            schema = json.dumps(tool, ensure_ascii=False, allow_nan=False)
            prompt = (
                f"<|im_start|>system\n# Tools\n\n<tools>\n{schema}\n</tools>\n\n"
                f"Before receiving the validation result, reply with this block only:\n{xml_call}\n\n"
                f"{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            )
        else:
            result = message_text(messages[-1]["content"])
            # The host has verified the tool result. Give the model only the decision task and evidence.
            prompt = (
                "<|im_start|>system\nChoose which artifact to keep for the next round: the parent or one of the "
                "measured candidates. Use the metric and direction, the measured values, the local best-epoch "
                "scores, and the training experience from earlier rounds. Keep the parent only when no candidate "
                "improved the metric. Use the artifact_id exactly. Reply with one JSON object containing "
                "artifact_id, a next_plan object with the jobs for the next round, and a short reason citing the "
                "measured scores.<|im_end|>\n"
                f"<|im_start|>user\nMeasured public validation evidence:\n{result}<|im_end|>\n"
            )
        response = self._complete_text(prompt + GENERATION_START, max_tokens=max_tokens, temperature=0)
        choice = response["choices"][0]
        output = choice["message"]["content"]
        finish_reason = self.receipt["finish_reason"]
        if not first_turn and (finish_reason == "tool_calls" or output.startswith("<tool_call>")):
            raise PyTrioError(f"PyTRiO final response {response['id']} repeated a tool call instead of returning JSON")
        if finish_reason not in {None, "stop", "tool_calls"}:
            raise PyTrioError(f"PyTRiO response {response['id']} stopped before completing the Pi turn")
        if first_turn:
            pattern = rf"[^<>]*<tool_call>\s*<function={re.escape(name)}>\s*</function>\s*</tool_call>"
            if not re.fullmatch(pattern, output):
                raise PyTrioError(f"PyTRiO response {response['id']} did not return one valid {name} call")
            choice["message"] = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
        choice["finish_reason"] = "tool_calls" if first_turn else "stop"
        return response

    def _complete_text(self, prompt, *, max_tokens, temperature):
        if self._request_limit is not None and self.requests_sent >= self._request_limit:
            raise PyTrioError("The PyTRiO request budget is exhausted")
        body = json.dumps({
            "model": self.model_name, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": temperature,
        }, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.requests_sent += 1
        connection = HTTPSConnection("pytrio.com", timeout=PYTRIO_TIMEOUT_SECONDS)
        started = monotonic()
        phase = "connecting to the service (DNS, TCP, or TLS)"
        try:
            connection.connect()
            phase = "sending the inference request"
            connection.request("POST", "/api/openai/v1/completions", body, {
                "Authorization": "Bearer " + self._api_key, "Content-Type": "application/json",
            })
            phase = "waiting for the response headers"
            response = connection.getresponse()
            if response.status != 200:
                raise PyTrioError(f"PyTRiO returned HTTP {response.status} after {monotonic() - started:.1f}s")
            phase = "reading the response body"
            body = response.read()
            phase = "decoding the response JSON"
            payload = json.loads(body)
        except (OSError, HTTPException, ValueError) as error:
            raise PyTrioError(
                f"PyTRiO failed while {phase} ({type(error).__name__}, {monotonic() - started:.1f}s elapsed)"
            ) from None
        finally:
            connection.close()
        if not isinstance(payload, dict) or not isinstance(payload.get("id"), str) or not payload["id"].strip():
            raise PyTrioError("PyTRiO did not return a response ID")
        response_id = payload["id"]
        choices = payload.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        content = choice.get("text")
        if isinstance(content, str):
            content = content.strip().removesuffix("<|im_end|>").strip()
        finish_reason = choice.get("finish_reason")
        has_reasoning = bool(
            choice.get("reasoning_content") or choice.get("reasoning")
            or (isinstance(content, str) and content.startswith("<think>"))
        )
        raw_usage = payload.get("usage")
        usage = {
            name: raw_usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(raw_usage, dict) and type(raw_usage.get(name)) is int and raw_usage[name] >= 0
        }
        model = payload.get("model")
        model = model if isinstance(model, str) and model else self.model_name
        self.receipts.append({
            "provider": "pytrio", "model": model, "response_id": response_id,
            "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
            "has_reasoning": has_reasoning, "usage": usage,
        })
        if not isinstance(content, str) or not content.strip():
            raise PyTrioError(
                f"PyTRiO response {response_id} has empty decision content "
                f"(finish_reason={self.receipt['finish_reason']}, has_reasoning={has_reasoning}, usage={usage})"
            )
        return {
            "id": response_id, "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": usage,
        }
