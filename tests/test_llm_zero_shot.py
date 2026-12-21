from src.ner.llm_zero_shot import entities_to_tags, parse_response, read_env, run_name_for, sample_indices, user_prompt

TOKENS = ["Angela", "Merkel", "visited", "Paris", "and", "Paris", "on", "Monday", "."]


def test_multiword_entity_gets_b_and_i_tags():
    tags, stats = entities_to_tags(TOKENS, [{"text": "Angela Merkel", "type": "per"}])
    assert tags[:3] == ["B-per", "I-per", "O"]
    assert stats == {"entities": 1, "invalid_type": 0, "not_found": 0}


def test_repeated_entity_maps_to_next_free_occurrence():
    tags, _ = entities_to_tags(TOKENS, [{"text": "Paris", "type": "geo"}, {"text": "Paris", "type": "geo"}])
    assert tags[3] == "B-geo" and tags[5] == "B-geo"


def test_unknown_type_and_missing_text_are_counted_not_tagged():
    tags, stats = entities_to_tags(TOKENS, [{"text": "Monday", "type": "DATE"}, {"text": "Berlin", "type": "geo"}])
    assert tags == ["O"] * len(TOKENS)
    assert stats["invalid_type"] == 1 and stats["not_found"] == 1


def test_type_is_case_insensitive_and_text_falls_back_to_lowercase_match():
    tags, _ = entities_to_tags(TOKENS, [{"text": "monday", "type": "TIM"}])
    assert tags[7] == "B-tim"


def test_parse_response_reads_ids_and_handles_code_fences():
    content = '```json\n{"sentences": [{"id": 1, "entities": [{"text": "Paris", "type": "geo"}]}, {"id": "2", "entities": []}]}\n```'
    assert parse_response(content) == {1: [{"text": "Paris", "type": "geo"}], 2: []}


def test_parse_response_returns_none_for_invalid_json():
    assert parse_response('{"sentences": [') is None
    assert parse_response('"just text"') is None


def test_user_prompt_numbers_sentences_from_one():
    assert user_prompt([["A", "b"], ["C"]]).splitlines()[1:] == ["1: A b", "2: C"]


def test_sample_indices_is_deterministic_and_sorted():
    first = sample_indices(100, 10, seed=42)
    assert first == sample_indices(100, 10, seed=42)
    assert first == sorted(first) and len(set(first)) == 10


def test_read_env_and_run_name(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nGEMINI_API_KEY=abc=1\n\n", encoding="utf-8")
    assert read_env(env) == {"GEMINI_API_KEY": "abc=1"}
    assert run_name_for("models/gemini-3.5-flash-lite") == "llm_gemini_3_5_flash_lite"
