"""Stable Unicode tokenization and transactional BM25 postings for Chunks."""

from __future__ import annotations

from collections import Counter
import re
import unicodedata

from sqlalchemy.orm import Session

from app.db.models.chunk_search import ChunkSearchIndex, ChunkSearchTerm

TOKENIZER_VERSION = "unicode-cjk-bigram-v1"
_WORDS = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u3400-\u9fff]+")


def tokenize_v1(text: str) -> list[str]:
    """Index words, identifiers and CJK characters/bigrams without locale state."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    for match in _WORDS.finditer(normalized):
        word = match.group()
        if "\u3400" <= word[0] <= "\u9fff":
            tokens.extend(word)
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            tokens.append(word[:128])
            if any(char in word for char in "._-"):
                tokens.extend(part[:128] for part in re.split(r"[._-]", word) if part)
    return tokens


def index_chunks(session: Session, chunks: list) -> None:
    """Write postings in the same transaction as newly published Chunk rows."""
    if not chunks:
        return
    session.flush()
    indexes = []
    terms = []
    for chunk in chunks:
        counts = Counter(tokenize_v1(chunk.chunk_text))
        indexes.append(ChunkSearchIndex(chunk_id=chunk.id, token_count=sum(counts.values()),
                                        tokenizer_version=TOKENIZER_VERSION))
        terms.extend(ChunkSearchTerm(chunk_id=chunk.id, token=token, frequency=count)
                     for token, count in counts.items())
    session.add_all([*indexes, *terms])
