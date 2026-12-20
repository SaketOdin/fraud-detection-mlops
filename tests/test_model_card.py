from __future__ import annotations

import re
from pathlib import Path

from fdm.registry.model_card import SECTIONS, render_model_card

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "MODEL_CARD_TEMPLATE.md"


def test_card_has_every_template_section(trained):
    card = render_model_card(trained.best, "fraud-detector", "3")
    template_sections = re.findall(r"^## (.+)$", TEMPLATE.read_text(encoding="utf-8"), flags=re.M)
    assert template_sections == SECTIONS
    for s in SECTIONS:
        assert f"## {s}" in card
    assert "synthetic data" in card.lower()
    assert "fraud-detector" in card and trained.best.model_id in card


def test_card_records_gate_decision(trained):
    card = render_model_card(trained.best, "fraud-detector", "4",
                             gate={"promote": False, "holdout_id": "abc", "reasons": ["PR-AUC too low"]})
    assert "REJECTED" in card and "PR-AUC too low" in card and "`abc`" in card
