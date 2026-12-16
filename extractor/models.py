"""Geometry-aware document model used by the extraction engine.

Every page is reduced to positioned tokens and visual lines.  Tokens come from
native PDF text, form-field (widget) values, OCR, or synthetic text for DOCX.
Field extraction never depends on absolute page coordinates - only on the
position of a value relative to its label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Token:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    source: str = "text"  # text | widget | ocr | ocr_ink | synthetic
    conf: float = 100.0
    page: int = 0
    hint: str = ""  # AcroForm field name hint (widget tokens only)

    def __post_init__(self) -> None:
        self.text = " ".join(str(self.text or "").split())
        self.x0 = float(self.x0)
        self.y0 = float(self.y0)
        self.x1 = float(self.x1)
        self.y1 = float(self.y1)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def width(self) -> float:
        return max(0.1, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.1, self.y1 - self.y0)


@dataclass
class Line:
    tokens: list[Token]
    page: int
    page_width: float
    page_height: float
    number: int = 0

    def __post_init__(self) -> None:
        self.tokens = sorted([t for t in self.tokens if t.text], key=lambda t: t.x0)

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)

    @property
    def x0(self) -> float:
        return min(t.x0 for t in self.tokens) if self.tokens else 0.0

    @property
    def y0(self) -> float:
        return min(t.y0 for t in self.tokens) if self.tokens else 0.0

    @property
    def x1(self) -> float:
        return max(t.x1 for t in self.tokens) if self.tokens else 0.0

    @property
    def y1(self) -> float:
        return max(t.y1 for t in self.tokens) if self.tokens else 0.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    def layout(self) -> tuple[str, list[tuple[int, int, Token]]]:
        """Return text plus character spans for every token."""
        parts: list[str] = []
        spans: list[tuple[int, int, Token]] = []
        pos = 0
        for i, tok in enumerate(self.tokens):
            if i:
                pos += 1
            start = pos
            pos += len(tok.text)
            spans.append((start, pos, tok))
            parts.append(tok.text)
        return " ".join(parts), spans


@dataclass
class PageData:
    number: int
    width: float
    height: float
    tokens: list[Token] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    native_text_chars: int = 0
    widget_values: int = 0
    image_coverage: float = 0.0
    ocr_used: bool = False
    ocr_modes: list[str] = field(default_factory=list)
    has_native_text: bool = False

    def finalize(self) -> None:
        self.lines = build_lines(self.tokens, self.number, self.width, self.height)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass
class Document:
    filename: str
    pages: list[PageData]
    file_type: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def lines(self) -> list[Line]:
        out: list[Line] = []
        for page in self.pages:
            out.extend(page.lines)
        return out

    @property
    def tokens(self) -> list[Token]:
        out: list[Token] = []
        for page in self.pages:
            out.extend(page.tokens)
        return out

    @property
    def text(self) -> str:
        return "\n".join(page.text for page in self.pages)

    @property
    def ocr_pages(self) -> list[int]:
        return [p.number for p in self.pages if p.ocr_used]


def _vertical_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def build_lines(tokens: Iterable[Token], page_number: int, page_width: float,
                page_height: float) -> list[Line]:
    """Cluster tokens into visual lines using vertical overlap and centre-y."""
    entries: list[dict] = []
    for tok in sorted(tokens, key=lambda t: (t.cy, t.x0)):
        if not tok.text:
            continue
        best_idx = None
        best_score = 0.0
        for idx in range(max(0, len(entries) - 14), len(entries)):
            ent = entries[idx]
            overlap = _vertical_overlap(tok.y0, tok.y1, ent["y0"], ent["y1"])
            min_h = max(0.5, min(tok.height, ent["y1"] - ent["y0"]))
            ratio = overlap / min_h
            centre_delta = abs(tok.cy - ent["cy"])
            score = 0.0
            if ratio >= 0.45:
                score = ratio + 0.3
            elif centre_delta <= 0.34 * min(tok.height, ent["avg_h"]):
                score = 0.25
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            entries.append({
                "tokens": [tok], "y0": tok.y0, "y1": tok.y1,
                "cy": tok.cy, "avg_h": tok.height,
            })
        else:
            ent = entries[best_idx]
            ent["tokens"].append(tok)
            ys = [t.y0 for t in ent["tokens"]]
            ye = [t.y1 for t in ent["tokens"]]
            hs = [t.height for t in ent["tokens"]]
            ent["y0"], ent["y1"] = min(ys), max(ye)
            ent["cy"] = (ent["y0"] + ent["y1"]) / 2.0
            ent["avg_h"] = sum(hs) / len(hs)

    # Merge entries that ended up with overlapping y-ranges (rare, but happens
    # when a tall token bridges two lines).
    entries.sort(key=lambda e: (e["y0"], min(t.x0 for t in e["tokens"])))
    merged: list[dict] = []
    for ent in entries:
        if merged:
            prev = merged[-1]
            overlap = _vertical_overlap(ent["y0"], ent["y1"], prev["y0"], prev["y1"])
            min_h = max(0.5, min(ent["y1"] - ent["y0"], prev["y1"] - prev["y0"]))
            if overlap / min_h >= 0.72 and abs(ent["cy"] - prev["cy"]) <= 0.2 * max(
                    ent["y1"] - ent["y0"], prev["y1"] - prev["y0"]):
                prev["tokens"].extend(ent["tokens"])
                prev["y0"] = min(prev["y0"], ent["y0"])
                prev["y1"] = max(prev["y1"], ent["y1"])
                prev["cy"] = (prev["y0"] + prev["y1"]) / 2.0
                continue
        merged.append(ent)

    lines: list[Line] = []
    for idx, ent in enumerate(merged, start=1):
        lines.append(Line(
            tokens=ent["tokens"], page=page_number,
            page_width=page_width, page_height=page_height, number=idx,
        ))
    return lines
