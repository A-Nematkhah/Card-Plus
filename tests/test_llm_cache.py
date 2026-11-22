"""Test the opt-in LLM response cache and its audit log."""

from card_plus.llm_cache import get_cached_response, put_cached_response


def test_llm_cache(tmp_path):
    put_cached_response(tmp_path, "hello", "world", model="m")
    assert get_cached_response(tmp_path, "hello", model="m") == "world"
    assert (tmp_path / "llm_prompt_response.jsonl").is_file()
