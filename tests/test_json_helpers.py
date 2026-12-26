import json

import pytest

from SimplerLLM.tools.json_helpers import extract_json_from_text


@pytest.mark.unit
def test_fenced_json_keeps_braces_and_escaped_quotes_in_strings():
    payload = {"snippet": 'print("}")', "path": r"docs\{draft", "count": 2}
    text = f"Here is the answer:\n```json\n{json.dumps(payload)}\n```"

    assert extract_json_from_text(text) == [payload]


@pytest.mark.unit
def test_embedded_objects_do_not_emit_their_children_as_extra_results():
    first = {"rows": [{"id": 1}, {"id": 2}]}
    second = {"rows": [{"id": 3}]}
    text = f"First: {json.dumps(first)}\nSecond: {json.dumps(second)}"

    assert extract_json_from_text(text) == [first, second]


@pytest.mark.unit
def test_invalid_braces_do_not_hide_a_later_object():
    assert extract_json_from_text('Use {name} in {"name": "Jane"}') == [{"name": "Jane"}]
    assert extract_json_from_text("Use {name}") is None


@pytest.mark.unit
def test_truncated_parent_does_not_turn_its_child_into_a_result():
    assert extract_json_from_text('Answer: {"parent": {"id": 1}') is None


@pytest.mark.unit
def test_rejected_parent_does_not_promote_a_later_child():
    text = 'Answer: {"parent": invalid, "child": {"id": 1}}'
    assert extract_json_from_text(text) is None


@pytest.mark.unit
def test_broken_quote_does_not_hide_a_separate_answer():
    text = 'Broken {"note": "oops } Answer: {"id": 1}'
    assert extract_json_from_text(text) == [{"id": 1}]


@pytest.mark.unit
def test_repeated_broken_fragments_preserve_only_the_separate_answer():
    fragments = r'{\"note\": \"oops }} ' * 128
    answer = 'Final: {"id": 1}'
    truncated = 'Next: {"note": "}", "child": {"id": 2}'
    assert extract_json_from_text(fragments) is None
    assert extract_json_from_text(fragments + answer + truncated) == [{"id": 1}]
