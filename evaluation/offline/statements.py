"""Parse the scored answer into citation-scoped Markdown statements."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# [n] is the current session alias. Keep historical [scope:n] readable. Zero
# and negative numbers are citation-shaped but can never resolve to an alias.
CITATION = re.compile(
    r"\[(?:[1-9][0-9]*|0|-[0-9]+|[^\[\]\s:]{1,100}:[0-9]+)\](?!\()"
)
FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
LIST = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+")
ABBREVIATION = re.compile(r"(?:\b(?:Eq|Fig|Sec|Tab|Dr|Mr|Mrs|e\.g|i\.e|vs)\.|\b(?:[A-Za-z]\.){2,})$", re.I)
MATH = re.compile(r"\$\$.+?\$\$|\$[^$]+\$", re.S)
END = re.compile(r"[。！？]|[.!?](?=\s|\[|$)")


@dataclass
class Statement:
    index: int
    text: str
    citations: list[str]
    citation_occurrences: list[str] = field(default_factory=list)


def _unique(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(text)))


def _plain(text: str) -> str:
    return CITATION.sub("", text).strip(" *_\t\r\n")


def _sentences(line: str) -> list[str]:
    protected = MATH.sub(lambda m: m.group().translate(str.maketrans(".!?。！？", "\ue000\ue001\ue002\ue003\ue004\ue005")), line)
    out, start = [], 0
    for match in END.finditer(protected):
        if ABBREVIATION.search(protected[start:match.end()]):
            continue
        end = match.end()
        while True:
            trailing = CITATION.match(protected, end)
            if not trailing:
                break
            end = trailing.end()
        out.append(protected[start:end].translate(str.maketrans("\ue000\ue001\ue002\ue003\ue004\ue005", ".!?。！？")))
        start = end
    if protected[start:].strip():
        out.append(protected[start:].translate(str.maketrans("\ue000\ue001\ue002\ue003\ue004\ue005", ".!?。！？")))
    return out


def split_statements(answer: str) -> list[Statement]:
    blocks: list[tuple[str, str]] = []
    fenced = False
    for raw in (answer or "").splitlines():
        if FENCE.match(raw):
            fenced = not fenced
            continue
        if fenced or not raw.strip() or HEADING.match(raw):
            continue
        line = raw.strip()
        if line.startswith("|"):
            if RULE.match(line):
                continue
            kind = "table"
        elif LIST.match(line):
            kind, line = "list", LIST.sub("", line)
        elif line.startswith("$$") or line.startswith(">"):
            kind = "block"
        else:
            kind = "text"
        if kind == "table" and blocks and blocks[-1][0] == "table":
            blocks[-1] = (kind, blocks[-1][1] + "\n" + line)
        else:
            blocks.append((kind, line))
    merged: list[tuple[str, str]] = []
    i = 0
    while i < len(blocks):
        kind, line = blocks[i]
        i += 1
        if kind == "text" and _unique(line) and _plain(line).endswith((":", "：")):
            while i < len(blocks) and blocks[i][0] in {"list", "table", "block"} and not _unique(blocks[i][1]):
                line += "\n" + blocks[i][1]
                i += 1
            kind = "block"
        elif kind == "table" and not _unique(line) and i < len(blocks):
            next_kind, following = blocks[i]
            if next_kind == "text" and _unique(following) and len(_plain(following)) <= 60:
                line += "\n" + following
                i += 1
        merged.append((kind, line))
    out: list[Statement] = []
    for kind, line in merged:
        for segment in [line] if kind in {"table", "block"} else _sentences(line):
            citations = _unique(segment)
            text = _plain(segment)
            if not re.search(r"[\w一-鿿]", text):
                if citations and out:
                    out[-1].citations = list(dict.fromkeys(out[-1].citations + citations))
                    out[-1].citation_occurrences.extend(CITATION.findall(segment))
                continue
            out.append(Statement(len(out), text, citations, CITATION.findall(segment)))
    return out
