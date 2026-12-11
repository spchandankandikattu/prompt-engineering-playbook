from src.llm import parse_json
from src.techniques import parse, to_label, majority


def test_to_label_variants():
    assert to_label("Sports") == "Sports"
    assert to_label("sci/tech.") == "Sci/Tech"
    assert to_label("**Business**") == "Business"
    assert to_label("This is about technology") == "Sci/Tech"
    assert to_label("Sports or Business") is None      # ambiguous answers are not guessed
    assert to_label("") is None


def test_cot_takes_last_answer_line():
    ans = "The story mentions a merger.\nAnswer: Business"
    assert parse("5_chain_of_thought", ans) == "Business"
    assert parse("5_chain_of_thought", "no answer line") is None


def test_json_parsing():
    assert parse("6_json_output", '```json\n{"section": "World", "confidence": "high"}\n```') == "World"
    assert parse_json("not json") is None


def test_majority_ignores_invalid():
    assert majority(["World", None, "World", "Sports"]) == "World"
    assert majority([None, None]) is None
