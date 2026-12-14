from app.ingest import chunk_document, load_chunks


def test_chunks_keep_parent_headings_and_facts():
    chunks = load_chunks()
    shipping = [c for c in chunks if c["document"] == "en_02_shipping_policy.md"]
    assert any("349" in c["text"] and "Shipping Policy" in c["text"] for c in shipping)


def test_every_doc_is_chunked_and_disclaimer_removed():
    chunks = load_chunks()
    assert len({c["document"] for c in chunks}) == 12
    assert not any("fictional company" in c["text"] for c in chunks)


def test_long_section_is_split_on_subheadings():
    text = "# T\n\n## A\n\n" + "intro\n\n" + "### B\n\n" + "x " * 400 + "\n\n### C\n\n" + "y " * 400
    chunks = chunk_document("t.md", text, limit=500)
    assert any(c["section"] == "T > A > B" for c in chunks)
    assert any(c["section"] == "T > A > C" for c in chunks)
