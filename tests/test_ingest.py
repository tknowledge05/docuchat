import pytest

from app.ingest import UnsupportedFileError, chunk_document, split_text


def test_split_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i}." for i in range(200))
    chunks = split_text(text, size=200, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_split_short_text_is_one_chunk():
    assert split_text("hello world", size=100, overlap=10) == ["hello world"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_split_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("x", size, overlap)


def test_chunk_text_file():
    chunks = chunk_document("notes.md", b"# Title\n\nSome content here.", 800, 100)
    assert len(chunks) == 1
    assert chunks[0].doc_name == "notes.md" and chunks[0].page is None


def test_unsupported_type():
    with pytest.raises(UnsupportedFileError):
        chunk_document("image.png", b"\x89PNG", 800, 100)
