import re
from typing import List, Dict, Any


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_paragraphs(text: str) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paragraphs


def _split_sentences(paragraph: str) -> List[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]
    return sentences


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """
    Split text into chunks with character-based size and overlap.
    Prefers paragraph/sentence boundaries; falls back to hard slicing if needed.
    Returns chunks with index and offsets for traceability.
    """
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    chunks: List[Dict[str, Any]] = []
    current = ""
    start_offset = 0
    index = 0

    paragraphs = _split_paragraphs(normalized)
    if not paragraphs:
        paragraphs = [normalized]

    def flush(force: bool = False) -> None:
        nonlocal current, start_offset, index
        if not current:
            return
        if len(current) <= chunk_size or force:
            end_offset = start_offset + len(current)
            chunks.append(
                {
                    "text": current,
                    "chunk_index": index,
                    "start_offset": start_offset,
                    "end_offset": end_offset,
                }
            )
            index += 1
            # overlap by chars for the next chunk
            if overlap > 0:
                start_offset = max(0, end_offset - overlap)
                current = current[-overlap:]
            else:
                start_offset = end_offset
                current = ""

    for paragraph in paragraphs:
        sentences = _split_sentences(paragraph) or [paragraph]
        for sentence in sentences:
            candidate = (current + " " + sentence).strip() if current else sentence
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                # If the single sentence is too large, hard split it.
                if current:
                    flush()
                while len(sentence) > chunk_size:
                    piece = sentence[:chunk_size]
                    end_offset = start_offset + len(piece)
                    chunks.append(
                        {
                            "text": piece,
                            "chunk_index": index,
                            "start_offset": start_offset,
                            "end_offset": end_offset,
                        }
                    )
                    index += 1
                    start_offset = max(0, end_offset - overlap) if overlap > 0 else end_offset
                    sentence = sentence[chunk_size - overlap :] if overlap > 0 else sentence[chunk_size:]
                current = sentence
        # Try to flush on paragraph boundary when close to size
        if len(current) >= chunk_size * 0.8:
            flush()

    flush(force=True)
    return chunks
