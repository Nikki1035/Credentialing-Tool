"""Local document ingestion: PDF text + form widgets + OCR, images, DOCX.

No network calls are made.  OCR uses a locally installed Tesseract binary.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import re
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .models import Document, PageData, Token

# ---------------------------------------------------------------------------
# Optional / lazily configured third-party imports
# ---------------------------------------------------------------------------

try:  # PyMuPDF >= 1.24 exposes both names; older versions only fitz.
    import pymupdf as fitz  # type: ignore
except Exception:  # pragma: no cover
    try:
        import fitz  # type: ignore
    except Exception:  # pragma: no cover
        fitz = None

try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


MAX_PDF_PAGES = 100
OCR_DPI = 300
# Pages with native text still need OCR when an embedded scan/overlay covers a
# meaningful share of the page (e.g. typed form + scanned handwritten values).
OCR_IMAGE_COVERAGE_THRESHOLD = 0.045


class ExtractionError(ValueError):
    """User-facing extraction failure."""


class TesseractMissingError(ExtractionError):
    pass


def configure_tesseract() -> str | None:
    """Point pytesseract at a local Tesseract executable, if present."""
    if pytesseract is None:
        return None
    candidates = []
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)
    candidates.extend([
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract") or "",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ])
    for cmd in candidates:
        if cmd and Path(cmd).is_file():
            pytesseract.pytesseract.tesseract_cmd = cmd
            return cmd
    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found
    return None


def tesseract_available() -> bool:
    cmd = configure_tesseract()
    return bool(cmd and Path(cmd).is_file())


def configure_mupdf() -> None:
    if fitz is None:
        return
    try:
        fitz.TOOLS.mupdf_display_errors(False)
        fitz.TOOLS.mupdf_display_warnings(False)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

def _run_tesseract_tsv(image: Image.Image, psm: int = 6,
                       min_conf: float = 15.0) -> list[dict]:
    if pytesseract is None:
        raise TesseractMissingError(
            "pytesseract is not installed. Install requirements locally and retry."
        )
    if not configure_tesseract():
        raise TesseractMissingError(
            "Tesseract OCR was not found. Install Tesseract locally or set the "
            "TESSERACT_CMD environment variable to tesseract.exe."
        )
    try:
        data = pytesseract.image_to_data(
            image, lang="eng", config=f"--oem 3 --psm {int(psm)}",
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:  # type: ignore[attr-defined]
        raise TesseractMissingError(
            "Tesseract OCR was not found. Install Tesseract locally or set "
            "TESSERACT_CMD to tesseract.exe."
        ) from exc
    except Exception as exc:
        raise ExtractionError("Local OCR could not process this page.") from exc

    words: list[dict] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if conf < 0 or conf < min_conf:
            continue
        left = float(data["left"][i])
        top = float(data["top"][i])
        width = float(data["width"][i])
        height = float(data["height"][i])
        if width <= 0 or height <= 0:
            continue
        words.append({
            "text": text, "x0": left, "y0": top,
            "x1": left + width, "y1": top + height, "conf": conf,
            "block": data.get("block_num", [0] * n)[i],
            "par": data.get("par_num", [0] * n)[i],
            "line": data.get("line_num", [0] * n)[i],
        })
    return words


def _render_page_gray(page) -> tuple[Image.Image, Image.Image, float]:
    """Render a PDF page to grayscale + RGB PIL images. Returns scale factor."""
    pix = page.get_pixmap(dpi=OCR_DPI, colorspace=fitz.csRGB, alpha=False)
    rgb = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    gray = ImageOps.grayscale(rgb)
    # Mild autocontrast helps faded scans without destroying faint ink.
    try:
        gray = ImageOps.autocontrast(gray, cutoff=1)
    except Exception:
        pass
    scale = OCR_DPI / 72.0
    return gray, rgb, scale


def _ink_only_image(rgb: Image.Image) -> Image.Image | None:
    """Extract coloured handwriting/ink from a scanned page, if present.

    Many scanned/overlay PDFs keep the printed form labels as a crisp native
    text layer while handwritten answers are rasterised in coloured ink.  An
    ink-only pass dramatically reduces Tesseract noise from the printed form.
    """
    if np is None:
        return None
    arr = np.asarray(rgb).astype("int16")
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    saturation = mx - mn
    dark = mn < 170
    colored = dark & (saturation > 20)
    # Require a meaningful amount of ink, but not a full-colour graphic page.
    ratio = float(colored.mean()) if colored.size else 0.0
    if ratio < 0.00035 or ratio > 0.22:
        return None
    mask = np.where(colored, 0, 255).astype("uint8")
    out = Image.fromarray(mask, mode="L")
    # Slight upscaling makes disconnected handwriting strokes easier to read.
    if out.width <= 1800:
        out = out.resize((int(out.width * 1.5), int(out.height * 1.5)),
                         Image.Resampling.LANCZOS)
    return out


def _tokens_from_tsv(words: list[dict], scale_x: float, scale_y: float,
                     page_no: int, source: str = "ocr") -> list[Token]:
    toks: list[Token] = []
    for w in words:
        toks.append(Token(
            text=w["text"],
            x0=w["x0"] / scale_x, y0=w["y0"] / scale_y,
            x1=w["x1"] / scale_x, y1=w["y1"] / scale_y,
            source=source, conf=float(w.get("conf", 0.0)), page=page_no,
        ))
    return toks


def _iou(a: tuple[float, float, float, float],
         b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.01, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.01, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 0.01)


def _token_bbox(t: Token) -> tuple[float, float, float, float]:
    return (t.x0, t.y0, t.x1, t.y1)


def _norm_dup_key(s: str) -> str:
    """Alphanumeric-only lowercase key for same-word copy detection."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _is_native_copy(tok: Token, native_tokens: list[Token],
                    threshold: float = 0.28) -> bool:
    """True when ``tok`` is an OCR re-read of an overlapping native token.

    Spatial overlap alone is NOT enough on cramped forms: a caption OCR'd
    just above a typed value (e.g. "Middle:" sitting over "Renee" on a
    scanned-and-typed application) overlaps the native box but is a
    DIFFERENT word, and dropping it would leave the caption without its
    value column.  Only treat the OCR token as a duplicate when the text
    also looks like the same word: equal, substring (one box merged or
    split differently), or high similarity (OCR misread of the same word).
    """
    tn = _norm_dup_key(tok.text)
    if not tn:
        return False
    tb = _token_bbox(tok)
    for o in native_tokens:
        ob = _token_bbox(o)
        iou = _iou(tb, ob)
        if iou < threshold:
            # centre inside expanded native box (catches OCR boxes that are
            # much larger than native words, e.g. one token spanning several)
            if not (o.x0 - 1 <= tok.cx <= o.x1 + 1 and o.y0 - 1 <= tok.cy <= o.y1 + 1):
                continue
            if iou < 0.12:
                continue
        on = _norm_dup_key(o.text)
        if not on:
            continue
        if on == tn:
            return True
        if len(tn) >= 3 and tn in on:
            return True
        if len(on) >= 3 and on in tn:
            return True
        if min(len(tn), len(on)) >= 4 and SequenceMatcher(None, tn, on).ratio() >= 0.72:
            return True
    return False


def _dedupe_ocr_tokens(tokens: list[Token], threshold: float = 0.32) -> list[Token]:
    """Keep the strongest token when full-page OCR and ink OCR overlap."""
    ranked = sorted(
        tokens,
        key=lambda t: (
            (1 if t.source == "ocr_ink" else 0) * 2
            + sum(ch.isdigit() for ch in t.text) * 0.8
            + len(t.text) * 0.15
            + t.conf / 120.0
        ),
        reverse=True,
    )
    kept: list[Token] = []
    for tok in ranked:
        if any(_iou(_token_bbox(tok), _token_bbox(k)) >= threshold for k in kept):
            continue
        kept.append(tok)
    kept.sort(key=lambda t: (t.y0, t.x0))
    return kept


def _image_coverage(page) -> float:
    try:
        infos = page.get_image_info(xrefs=True) or []
    except Exception:
        infos = []
    page_area = max(1.0, page.rect.width * page.rect.height)
    total = 0.0
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        ix0 = max(0.0, float(bbox[0]))
        iy0 = max(0.0, float(bbox[1]))
        ix1 = min(float(page.rect.width), float(bbox[2]))
        iy1 = min(float(page.rect.height), float(bbox[3]))
        if ix1 > ix0 and iy1 > iy0:
            total += (ix1 - ix0) * (iy1 - iy0) / page_area
    return min(1.0, total)


# ---------------------------------------------------------------------------
# PDF ingestion
# ---------------------------------------------------------------------------

def _is_meaningful_widget_value(widget) -> bool:
    try:
        ftype = (widget.field_type_string or "").lower()
    except Exception:
        ftype = ""
    if "check" in ftype or "radio" in ftype:
        return False
    value = widget.field_value
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if text.lower() in {"", "off", "false", "0", "none", "null"}:
        return False
    return True


def _is_checked(widget) -> bool:
    value = widget.field_value
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"", "off", "false", "0", "no", "none", "null"}:
        return False
    return True


def _widget_tokens(widget, page_no: int) -> list[Token]:
    try:
        rect = widget.rect
        x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    except Exception:
        return []
    value = str(widget.field_value or "").strip()
    if not value:
        return []
    lines = [ln.strip() for ln in value.splitlines() if ln.strip()]
    if not lines:
        return []
    out: list[Token] = []
    line_h = (y1 - y0) / max(1, len(lines))
    try:
        hint = str(getattr(widget, "field_name", "") or "")
    except Exception:
        hint = ""
    for idx, line in enumerate(lines):
        ly0 = y0 + idx * line_h
        ly1 = ly0 + line_h
        # A single token per widget line preserves the text exactly; line
        # clustering will place it on the visual row of its rect.
        out.append(Token(
            text=line, x0=x0, y0=ly0, x1=x1, y1=ly1,
            source="widget", conf=100.0, page=page_no, hint=hint,
        ))
    return out


def extract_pdf_pages(data: bytes, filename: str,
                      ocr_mode: str = "auto") -> Document:
    if fitz is None:
        raise ExtractionError(
            "PyMuPDF is not installed. Install it locally with 'pip install pymupdf'."
        )
    configure_mupdf()
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError("Unable to open the PDF.") from exc

    if pdf.page_count == 0:
        pdf.close()
        raise ExtractionError("PDF contains no pages.")
    if pdf.page_count > MAX_PDF_PAGES:
        pdf.close()
        raise ExtractionError(
            f"PDF exceeds the {MAX_PDF_PAGES}-page processing limit."
        )

    pages: list[PageData] = []
    checkbox_states: list[dict] = []
    try:
        for page_index in range(pdf.page_count):
            page_no = page_index + 1
            page = pdf.load_page(page_index)
            width = float(page.rect.width)
            height = float(page.rect.height)
            tokens: list[Token] = []
            native_tokens: list[Token] = []

            # ---- native text layer ----
            native_text = ""
            try:
                native_text = page.get_text("text") or ""
            except Exception:
                native_text = ""
            try:
                raw_words = page.get_text("words", sort=False) or []
            except Exception:
                raw_words = []
            for w in raw_words:
                try:
                    x0, y0, x1, y1, text = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])
                except Exception:
                    continue
                text = text.strip()
                if not text:
                    continue
                tok = Token(text=text, x0=x0, y0=y0, x1=x1, y1=y1,
                            source="text", conf=100.0, page=page_no)
                native_tokens.append(tok)
                tokens.append(tok)

            # ---- AcroForm widgets ----
            widget_tokens: list[Token] = []
            widget_values = 0
            try:
                widgets = list(page.widgets() or [])
            except Exception:
                widgets = []
            for widget in widgets:
                try:
                    checked = _is_checked(widget)
                    rect = widget.rect
                    checkbox_states.append({
                        "page": page_no,
                        "name": str(getattr(widget, "field_name", "") or ""),
                        "rect": [float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])],
                        "checked": checked,
                        "type": str(getattr(widget, "field_type_string", "") or ""),
                    })
                except Exception:
                    pass
                if _is_meaningful_widget_value(widget):
                    wt = _widget_tokens(widget, page_no)
                    if wt:
                        widget_tokens.extend(wt)
                        tokens.extend(wt)
                        widget_values += len(wt)

            # ---- OCR decision ----
            native_chars = len(re.sub(r"\s+", "", native_text))
            image_cov = _image_coverage(page)
            has_native = native_chars >= 20
            need_ocr = False
            if ocr_mode == "text":
                # User-declared text-based document: embedded text layer and
                # widgets only — no OCR pass (faster, and OCR noise cannot
                # pollute the clean text).
                need_ocr = False
            elif ocr_mode == "handwritten":
                # User-declared handwritten/scanned document: OCR every page
                # (plus the coloured-ink pass where applicable), even when a
                # native text layer is present (scanner OCR of handwriting is
                # unreliable; the fresh pass is worth it).
                need_ocr = True
            elif widget_values == 0:
                if not has_native and not native_tokens:
                    need_ocr = True
                elif image_cov >= OCR_IMAGE_COVERAGE_THRESHOLD:
                    need_ocr = True
                elif native_chars < 20:
                    need_ocr = True
            # A page with a screen-filling scan but no native text is covered by
            # the first branch.  Pages with widget values already carry data.
            ocr_used = False
            ocr_modes: list[str] = []

            if need_ocr:
                gray, rgb, scale = _render_page_gray(page)
                # 1) Full-page OCR.
                words = _run_tesseract_tsv(gray, psm=6, min_conf=18.0)
                ocr_tokens = _tokens_from_tsv(words, scale, scale, page_no, "ocr")
                if has_native and native_tokens:
                    # Native text is crisp; drop OCR re-reads of it — but only
                    # when the text matches too.  A caption overlapping a typed
                    # value ("Middle:" over "Renee") is a different word and
                    # must survive so it can still anchor its value column.
                    ocr_tokens = [
                        t for t in ocr_tokens
                        if not _is_native_copy(t, native_tokens, threshold=0.24)
                    ]
                # 2) Coloured-ink-only pass for overlay scans that have a native
                #    label layer (typed form + scanned/handwritten answers).
                ink_tokens: list[Token] = []
                if has_native and native_tokens:
                    ink_img = _ink_only_image(rgb)
                    if ink_img is not None:
                        ink_words = _run_tesseract_tsv(ink_img, psm=11, min_conf=0.0)
                        ix_scale = ink_img.width / max(1e-6, width)
                        iy_scale = ink_img.height / max(1e-6, height)
                        ink_tokens = _tokens_from_tsv(
                            ink_words, ix_scale, iy_scale, page_no, "ocr_ink"
                        )
                        filtered: list[Token] = []
                        for t in ink_tokens:
                            if _is_native_copy(t, native_tokens, threshold=0.22):
                                continue
                            # Discard punctuation-only / low-information noise.
                            if not re.search(r"[A-Za-z0-9]", t.text):
                                continue
                            if len(t.text) == 1 and t.conf < 35:
                                continue
                            filtered.append(t)
                        ink_tokens = filtered
                # Merge + spatially dedupe OCR and ink tokens.
                combined = _dedupe_ocr_tokens(ocr_tokens + ink_tokens)
                tokens.extend(combined)
                ocr_used = True
                if ocr_tokens:
                    ocr_modes.append("ocr")
                if ink_tokens:
                    ocr_modes.append("ocr_ink")

            page_data = PageData(
                number=page_no, width=width, height=height, tokens=tokens,
                native_text_chars=native_chars, widget_values=widget_values,
                image_coverage=image_cov, ocr_used=ocr_used, ocr_modes=ocr_modes,
                has_native_text=has_native,
            )
            page_data.finalize()
            pages.append(page_data)

        metadata = {
            "page_count": pdf.page_count,
            "producer": (pdf.metadata or {}).get("producer", "") if pdf.metadata else "",
            "title": (pdf.metadata or {}).get("title", "") if pdf.metadata else "",
            "checkboxes": checkbox_states,
        }
        return Document(filename=filename, pages=pages, file_type="pdf",
                        metadata=metadata)
    finally:
        try:
            pdf.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Image / DOCX ingestion
# ---------------------------------------------------------------------------

def extract_image_document(data: bytes, filename: str) -> Document:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ExtractionError("The uploaded image could not be decoded.") from exc

    width, height = float(rgb.width), float(rgb.height)
    gray = ImageOps.grayscale(rgb)
    words = _run_tesseract_tsv(gray, psm=6, min_conf=16.0)
    tokens = _tokens_from_tsv(words, 1.0, 1.0, 1, "ocr")
    page = PageData(
        number=1, width=width, height=height, tokens=tokens,
        native_text_chars=0, widget_values=0, image_coverage=1.0,
        ocr_used=True, ocr_modes=["ocr"], has_native_text=False,
    )
    page.finalize()
    return Document(filename=filename, pages=[page], file_type="image",
                    metadata={"page_count": 1, "checkboxes": []})


def extract_image_bytes(data: bytes, filename: str) -> Document:
    return extract_image_document(data, filename)


def extract_docx_document(data: bytes, filename: str) -> Document:
    try:
        from docx import Document as DocxDocument
    except Exception as exc:  # pragma: no cover
        raise ExtractionError(
            "python-docx is not installed. Install it locally to process DOCX files."
        ) from exc
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError("Unable to read the DOCX document.") from exc

    # Convert paragraphs and table rows into synthetic positioned text lines.
    entries: list[str] = []
    for para in doc.paragraphs:
        text = " ".join((para.text or "").split())
        if text:
            entries.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = []
            seen_tcs = set()
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tcs:
                    continue
                seen_tcs.add(tc_id)
                text = " ".join((cell.text or "").split())
                if text:
                    cells.append(text)
            if cells:
                entries.append("   ".join(cells))

    page_width = 612.0
    line_h = 15.0
    top = 40.0
    bottom = 760.0
    tokens: list[Token] = []
    page_no = 1
    y = top
    for text in entries:
        if y + line_h > bottom:
            page_no += 1
            y = top
        # Synthetic pieces: split table cells if present so spacing preserves
        # separate fields on one row.
        parts = [p.strip() for p in re.split(r"\s{3,}", text) if p.strip()]
        x = 40.0
        for part in parts:
            avail = max(8.0, page_width - x - 10.0)
            est_w = max(8.0, min(avail, len(part) * 5.2))
            tokens.append(Token(
                text=part, x0=x, y0=y, x1=x + est_w, y1=y + 10.0,
                source="synthetic", conf=100.0, page=page_no,
            ))
            x += est_w + 8.0
            if x >= page_width - 18.0:
                x = 40.0
                y += line_h
                if y + line_h > bottom:
                    page_no += 1
                    y = top
        y += line_h

    pages: list[PageData] = []
    for pno in range(1, page_no + 1):
        ptoks = [t for t in tokens if t.page == pno]
        page = PageData(
            number=pno, width=page_width,
            height=max(792.0, (max((t.y1 for t in ptoks), default=0.0) + 50.0)),
            tokens=ptoks, native_text_chars=sum(len(t.text) for t in ptoks),
            widget_values=0, image_coverage=0.0, ocr_used=False,
            has_native_text=True,
        )
        page.finalize()
        pages.append(page)
    if not pages:
        empty = PageData(number=1, width=page_width, height=792.0)
        empty.finalize()
        pages.append(empty)
    return Document(filename=filename, pages=pages, file_type="docx",
                    metadata={"page_count": len(pages), "checkboxes": []})


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


def extract_document(data: bytes, filename: str, ocr_mode: str = "auto") -> Document:
    """Dispatch ingestion by file extension (PDF, DOCX, or image)."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".docx":
        return extract_docx_document(data, filename)
    if ext in _IMAGE_EXTS:
        return extract_image_document(data, filename)
    return extract_pdf_pages(data, filename, ocr_mode=ocr_mode)
