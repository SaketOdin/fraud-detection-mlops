"""Analyst case notes: turn SHAP reasons into a short plain-English note.

Port: :class:`CaseNoteWriter`. Adapters:

* :class:`FakeCaseNoteWriter` -- deterministic template; the default, and what tests use;
* :class:`ClaudeCaseNoteWriter` -- Claude via the ``anthropic`` SDK.

Claude request conventions: ``claude-opus-5-5``, adaptive thinking, ``output_config.effort``
(low: this is a short summarisation), the beta endpoint with the server-side refusal fallback,
the system prompt prompt-cached, no sampling parameters / prefill / forced tool choice, and
``stop_reason`` checked before reading content. The model only *describes* the decision; it never
changes the score or the action. Any API failure degrades to the template note.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import Any, Protocol

from fdm.features.definitions import DESCRIPTIONS

FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """You write case notes for card-fraud analysts.

You receive one scored transaction: the model's fraud probability, the action already taken
(approve / review / decline) and the top features that pushed the score up, with their values and
SHAP contributions in log-odds units.

Write 2-4 plain sentences an analyst can read in ten seconds:
- say what the transaction is and the action taken;
- explain the main reasons in everyday language (for example "first purchase from this device",
  "12 card transactions in the last hour"), most important first;
- suggest one concrete check for the analyst when the action is review.

Rules: describe only what is in the input; do not invent customer details, history or outcomes;
do not restate raw SHAP numbers; do not second-guess or change the action. Output the note only."""


@dataclass(frozen=True)
class CaseContext:
    txn_id: str
    amount: float
    merchant_category: str
    is_online: bool
    score: float
    decision: str
    reasons: list[dict[str, Any]] = field(default_factory=list)
    model_version: str = ""


@dataclass(frozen=True)
class CaseNote:
    text: str
    provider: str
    model: str | None = None
    stop_reason: str | None = None
    degraded: bool = False


class CaseNoteWriter(Protocol):
    def write(self, ctx: CaseContext) -> CaseNote: ...


def _reason_phrase(r: dict[str, Any]) -> str:
    f, v = str(r["feature"]), float(r["value"])
    desc = DESCRIPTIONS.get(f, f)
    if f in ("card_new_device", "is_online", "is_night") or f.startswith("cat_"):
        return desc
    if f.endswith("_secs") or f == "card_secs_since_last":
        return f"{desc}: {v / 60:.0f} min"
    if "_amt_" in f or f == "amount":
        return f"{desc}: ${v:,.2f}"
    if f == "merchant_risk":
        return f"{desc}: {v:.1%}"
    if f in ("card_geo_km",):
        return f"{desc}: {v:,.0f} km"
    if f == "card_geo_kmh":
        return f"{desc}: {v:,.0f} km/h"
    return f"{desc}: {v:,.2f}" if not float(v).is_integer() else f"{desc}: {v:,.0f}"


class FakeCaseNoteWriter:
    """Deterministic, offline. Good enough to read; used in tests and by default."""

    def write(self, ctx: CaseContext) -> CaseNote:
        channel = "online" if ctx.is_online else "card-present"
        head = (f"{channel.capitalize()} {ctx.merchant_category.replace('_', ' ')} transaction of "
                f"${ctx.amount:,.2f} scored {ctx.score:.1%} and was set to {ctx.decision.upper()}.")
        if ctx.reasons:
            body = " Main drivers: " + "; ".join(_reason_phrase(r) for r in ctx.reasons) + "."
        else:
            body = " No feature pushed the score up materially."
        tail = ""
        if ctx.decision == "review":
            tail = " Suggested check: confirm the device and location with the cardholder."
        return CaseNote(text=head + body + tail, provider="fake")


def _user_message(ctx: CaseContext) -> str:
    reasons = "\n".join(
        f"  <reason feature=\"{escape(str(r['feature']))}\" "
        f"meaning=\"{escape(DESCRIPTIONS.get(str(r['feature']), ''))}\" "
        f"value=\"{float(r['value']):.4g}\" shap=\"{float(r['contribution']):.3f}\"/>"
        for r in ctx.reasons
    )
    channel = "online" if ctx.is_online else "card-present"
    return (f"<transaction id=\"{escape(ctx.txn_id)}\" amount=\"{ctx.amount:.2f}\" "
            f"category=\"{escape(ctx.merchant_category)}\" channel=\"{channel}\">\n"
            f"  <score>{ctx.score:.4f}</score>\n  <action>{escape(ctx.decision)}</action>\n{reasons}\n</transaction>")


class ClaudeCaseNoteWriter:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 2000,
                 client: Any | None = None) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            from anthropic import Anthropic  # lazy: offline runs never import the SDK

            client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self._client: Any = client
        self._fallback = FakeCaseNoteWriter()

    def write(self, ctx: CaseContext) -> CaseNote:
        try:
            message = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                # identical for every call: cache it
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": _user_message(ctx)}],
            )
        except Exception as exc:  # network / auth / rate limit after SDK retries -> template note
            note = self._fallback.write(ctx)
            return CaseNote(text=note.text, provider="fake", model=None, stop_reason=f"error:{type(exc).__name__}",
                            degraded=True)
        stop = getattr(message, "stop_reason", None)
        if stop == "refusal":
            note = self._fallback.write(ctx)
            return CaseNote(text=note.text, provider="fake", model=self.model, stop_reason=stop, degraded=True)
        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()
        if not text:
            note = self._fallback.write(ctx)
            return CaseNote(text=note.text, provider="fake", model=self.model, stop_reason=stop, degraded=True)
        if stop == "max_tokens":
            text += " [truncated]"
        model = str(getattr(message, "model", self.model))
        return CaseNote(text=text, provider="claude", model=model, stop_reason=stop, degraded=stop != "end_turn")


def make_writer(provider: str, model: str, effort: str, max_tokens: int) -> CaseNoteWriter:
    if provider == "claude":
        return ClaudeCaseNoteWriter(model=model, effort=effort, max_tokens=max_tokens)
    return FakeCaseNoteWriter()
