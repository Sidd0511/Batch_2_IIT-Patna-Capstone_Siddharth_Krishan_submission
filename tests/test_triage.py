# Tests for the triage rules. No LLM needed.
from agent.triage import triage


def test_leak_raises_to_high():
    result = triage("Bathroom pipe", "Water is leaking under the basin", "Medium")
    assert result["priority"] == "High"
    assert "leak" in result["priority_reason"]
    assert result["sla"] == "4 hours"


def test_rules_never_lower_priority():
    assert triage("Notice board", "Please update the notice board", "High")["priority"] == "High"


def test_low_with_broken_becomes_medium():
    assert triage("Bench", "The garden bench is broken", "Low")["priority"] == "Medium"


def test_suggestion_kept_when_no_rule_matches():
    result = triage("Plant request", "Please add plants near Gate 2", "Low")
    assert result == {"priority": "Low", "priority_reason": "Low as suggested by the assistant.", "sla": "3 working days"}
