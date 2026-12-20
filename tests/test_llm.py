"""Case notes. The real API is never called: the Claude adapter gets a fake client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fdm.llm.case_notes import FALLBACK_BETA, CaseContext, ClaudeCaseNoteWriter, FakeCaseNoteWriter

CTX = CaseContext(txn_id="t1", amount=812.5, merchant_category="electronics", is_online=True, score=0.42,
                  decision="review", reasons=[{"feature": "card_new_device", "value": 1.0, "contribution": 1.2},
                                              {"feature": "card_cnt_1h", "value": 9.0, "contribution": 0.8}])


class FakeMessages:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response, self.exc = response, exc

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def client_with(messages: FakeMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def reply(text: str, stop: str = "end_turn") -> Any:
    blocks = [SimpleNamespace(type="thinking", thinking="..."), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(stop_reason=stop, model="claude-opus-5-5", content=blocks)


def test_fake_writer_is_deterministic_and_grounded():
    a, b = FakeCaseNoteWriter().write(CTX), FakeCaseNoteWriter().write(CTX)
    assert a == b and a.provider == "fake"
    assert "$812.50" in a.text and "REVIEW" in a.text and "first time this device" in a.text
    assert "9" in a.text


def test_claude_request_follows_conventions():
    msgs = FakeMessages(reply("Online electronics purchase sent to review."))
    note = ClaudeCaseNoteWriter(client=client_with(msgs)).write(CTX)
    assert note.provider == "claude" and not note.degraded and note.text.startswith("Online")
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert [m["role"] for m in kw["messages"]] == ["user"]  # no assistant prefill
    for banned in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
        assert banned not in kw
    assert "budget_tokens" not in kw["thinking"]


def test_refusal_and_errors_degrade_to_template():
    refused = ClaudeCaseNoteWriter(client=client_with(FakeMessages(reply("", stop="refusal")))).write(CTX)
    assert refused.degraded and refused.provider == "fake" and refused.stop_reason == "refusal"
    boom = ClaudeCaseNoteWriter(client=client_with(FakeMessages(exc=RuntimeError("network")))).write(CTX)
    assert boom.degraded and boom.stop_reason == "error:RuntimeError" and "$812.50" in boom.text
    cut = ClaudeCaseNoteWriter(client=client_with(FakeMessages(reply("partial", stop="max_tokens")))).write(CTX)
    assert cut.text.endswith("[truncated]") and cut.degraded
