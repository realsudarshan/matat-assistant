"""Load docs -> chunk by heading hierarchy -> embed -> save index.

Run once:  python -m app.ingest
"""
import json
import re
from pathlib import Path

import numpy as np

from app.config import DATA_DIR, EMBED_MODEL, INDEX_DIR, MAX_CHUNK_CHARS

# One-line italic disclaimer at the top of each doc ("*... fictional company ...*").
DISCLAIMER = re.compile(r"^\*[^*\n]+\*\s*$", re.MULTILINE)
MAX_HEADING_LEVEL = 4


def split_paragraphs(text: str, limit: int) -> list[str]:
    """Last resort for an oversized section: group whole paragraphs under the limit."""
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        if current and len(current) + len(para) > limit:
            parts.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def split_by_level(text: str, level: int) -> list[tuple[str | None, str]]:
    """Split on headings of exactly `level` (# * level). Text before the first one has heading None."""
    pattern = re.compile(rf"^{'#' * level}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        return [(None, text)]
    pieces = []
    if text[: matches[0].start()].strip():
        pieces.append((None, text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pieces.append((m.group(1), text[m.end():end]))
    return pieces


def build_chunks(text: str, path: list[str], level: int, limit: int) -> list[tuple[list[str], str]]:
    """Keep a section whole if it fits; otherwise split on the next heading level down."""
    out = []
    for heading, body in split_by_level(text, level):
        new_path = path + [heading] if heading else path
        body = body.strip()
        if not body:
            continue
        if len(body) <= limit or level >= MAX_HEADING_LEVEL:
            out.extend((new_path, part) for part in split_paragraphs(body, limit))
        else:
            out.extend(build_chunks(body, new_path, level + 1, limit))
    return out


def chunk_document(doc_name: str, text: str, limit: int = MAX_CHUNK_CHARS) -> list[dict]:
    text = DISCLAIMER.sub("", text)
    chunks = []
    for path, body in build_chunks(text, [], 1, limit):
        breadcrumb = " > ".join(path) if path else doc_name
        chunks.append(
            {
                "document": doc_name,
                "section": breadcrumb,
                # Breadcrumb is part of the text, so a chunk like "Standard delivery"
                # still carries its parents ("Shipping Policy > Delivery inside Israel").
                "text": f"{breadcrumb}\n{body}",
            }
        )
    return chunks


def load_chunks(data_dir: Path = DATA_DIR) -> list[dict]:
    files = sorted(p for p in data_dir.iterdir() if p.suffix in {".md", ".txt"})
    if not files:
        raise SystemExit(f"No .md/.txt files found in {data_dir}")
    chunks: list[dict] = []
    for path in files:
        chunks.extend(chunk_document(path.name, path.read_text(encoding="utf-8")))
    return chunks


def main() -> None:
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    print(f"{len({c['document'] for c in chunks})} docs -> {len(chunks)} chunks")

    model = SentenceTransformer(EMBED_MODEL)
    # e5 models expect the "passage: " prefix on documents.
    vectors = model.encode(
        [f"passage: {c['text']}" for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors.astype(np.float32))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Index saved to {INDEX_DIR}")


if __name__ == "__main__":
    main()
