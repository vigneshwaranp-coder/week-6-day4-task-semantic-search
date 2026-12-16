
from src.pipeline import chunk_text, stable_chunk_id

def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(1100))
    result = chunk_text(text, chunk_size=100, overlap=20)
    assert len(result) > 1
    assert all(item["text"] for item in result)
    assert result[1]["start_token"] == 80
    assert result[0]["end_token"] == 100

def test_stable_chunk_id_is_repeatable_and_changes_with_content():
    first = stable_chunk_id("doc1", 1, 0, "same chunk text")
    repeated = stable_chunk_id("doc1", 1, 0, "same chunk text")
    changed = stable_chunk_id("doc1", 1, 0, "different chunk text")
    assert first == repeated
    assert first != changed
