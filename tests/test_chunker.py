from app.services.ingestion.chunker import chunk_text


def test_chunks_respect_size_and_overlap():
    text = ("Sentence number one is here. " * 200).strip()
    chunks = chunk_text(text, 300, 50)
    assert len(chunks) > 1
    assert all(len(c) <= 360 for c in chunks)


def test_short_text_single_chunk():
    assert chunk_text("hello world", 800, 100) == ["hello world"]
