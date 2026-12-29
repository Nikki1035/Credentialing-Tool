"""Form-type-aware provider data extraction profiles.

Architecture (2026 expansion):

* ``FORM_REGISTRY`` is the single source of truth for every supported form.
  Each entry carries a detection key, human label, form family, kind
  (``provider`` or ``reference``), widget-hint trust mode, weighted detection
  patterns and the extractor to run.  Registry order is the tie-break order
  used by :func:`detect_form_type`.
* :func:`detect_form_type` scores every registry entry against the lowered,
  whitespace-normalised document text and returns the best match with a
  confidence, an input mode and the matched patterns.
* Location segmentation is driven by *document-order heading/label anchors*
  (``Primary Practice Location``, ``Secondary Office``, ``LOCATION # N``,
  ``Attachment F – Other Practice Locations``, ``Section H/I`` …), never by
  absolute page numbers, so shuffled page order cannot change results.
* :func:`extract_form` is the single entry point: it detects (or accepts) the
  form type, extracts label-anchored observations once, and returns a
  structured ``{fields, locations, detection, …}`` payload consumed by the
  resolver and the server.  ``extract_provider_data`` is a thin compatibility
  wrapper that flattens the same payload.
"""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .models import Document, PageData, Line, Token
from .fields import (
    Observation, extract_observations, normalize_field_value, parse_combined_name,
    _NAME_STOPWORDS, _looks_like_name_code,
)
from .normalize import normalize_tax_id


# ---------------------------------------------------------------------------
# Form registry
# ---------------------------------------------------------------------------

def _P(*pairs: Tuple[str, float]) -> List[Tuple[re.Pattern, float, str]]:
    return [(re.compile(p, re.IGNORECASE), w, p) for p, w in pairs]


FORM_REGISTRY: List[Dict[str, Any]] = [
    {
        "key": "caqh_application",
        "label": "CAQH Provider Application",
        "family": "caqh",
        "kind": "provider",
        "trust_hints": "person",
        "extractor": "caqh",
        "patterns": _P(
            (r"caqh\s+automatically\s+applies", 0.95),
            (r"\bstd\.?\s*app\.?\s*v\.?\s*5", 0.82),
            (r"section\s+1\s+personal\s+information\s+and\s+professional\s+ids", 0.60),
            (r"\bprovider\s+application\b", 0.60),
        ),
    },
    {
        "key": "nh_caqh_data_form",
        "label": "NH CAQH Provider Data Form",
        "family": "nh",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "nh",
        "patterns": _P(
            (r"caqh\s+provider\s+data\s+form", 0.95),
            (r"use\s+this\s+form\s+to\s+enroll\s+a\s+medical\s+practitioner\s+only", 0.90),
        ),
    },
    {
        "key": "kentucky_kaper",
        "label": "Kentucky KAPER-1 Provider Evaluation / Reevaluation",
        "family": "kaper",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"kaper[\s\-]*1", 0.96),
            (r"caqh\s+automatically\s+applies", 0.80),
            (r"\bstd\.?\s*app\.?\s*v\.?\s*5", 0.80),
            (r"section\s+1\s+personal\s+information\s+and\s+professional\s+ids", 0.65),
            (r"\bprovider\s+application\b", 0.60),
        ),
    },
    {
        "key": "kentucky_code_lists",
        "label": "Kentucky KAPER-1 Code Lists",
        "family": "reference",
        "kind": "reference",
        "trust_hints": "none",
        "extractor": None,
        "patterns": _P(
            (r"^\s*code\s+lists\b", 0.98),
            (r"provider\s+type\s+codes", 0.85),
            (r"\bkaper[\s\-]*1\b", 0.60),
        ),
    },
    {
        "key": "louisiana_standardized",
        "label": "Louisiana Standardized Credentialing Application",
        "family": "louisiana",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"louisiana\s+standardized\s+credentialing\s+application", 0.95),
            (r"last\s+revised\s+05/2026", 0.85),
            (r"institution\s*/\s*group\s*/\s*clinic\s+name", 0.80),
            (r"name\s+to\s+which\s+employer\s+identification\s+number", 0.80),
            (r"tax\s+identification\s+number", 0.75),
            (r"primary\s+practice\s+location", 0.70),
        ),
    },
    {
        "key": "louisiana_bulletin",
        "label": "Louisiana Bulletin – Standardized Credentialing Update",
        "family": "reference",
        "kind": "reference",
        "trust_hints": "none",
        "extractor": None,
        "patterns": _P(
            (r"bulletin\s+\d{4}-\d{2}", 0.98),
            (r"re:\s*[a-z ]*standardized\s+credentialing", 0.88),
            (r"louisiana\s+standardized\s+credentialing\s+application", 0.80),
        ),
    },
    {
        "key": "texas_standard",
        "label": "Texas Standardized Credentialing Application",
        "family": "texas",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"texas\s+standardized\s+credentialing\s+application", 0.95),
            (r"\blhl\s*234\b", 0.88),
            (r"attachment\s+f\b", 0.80),
            (r"practice\s+location\s+address\s+primary", 0.75),
            (r"section\s+i\s*-\s*individual\s+information", 0.70),
        ),
    },
    {
        "key": "oklahoma_uniform",
        "label": "Oklahoma Uniform Credentialing Application",
        "family": "oklahoma",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"oklahoma\s+state\s+department\s+of\s+health", 0.96),
            (r"oklahoma\.gov/health", 0.88),
            (r"section\s+14:\s*additional\s+information", 0.85),
            (r"uniform\s+credentialing\s+application\s+frequently\s+asked\s+questions", 0.90),
            (r"uniform\s+credentialing\s+application", 0.80),
            (r"section\s+11:\s*office\s+information", 0.80),
        ),
    },
    {
        "key": "mississippi_participating",
        "label": "Mississippi Participating Physician Application",
        "family": "mississippi",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"mississippi\s+participating\s+physician", 0.95),
            (r"regulation\s+no\.?\s*88[\s-]*101", 0.95),
            (r"mississippi\s+insurance\s+department", 0.86),
            (r"heath\s+care\s+professional\s+credentialing\s+verification", 0.80),
            (r"part\s+3\s+chapter\s+11", 0.70),
        ),
    },
    {
        "key": "north_carolina_uniform",
        "label": "North Carolina Uniform Provider Credentialing Application",
        "family": "north_carolina",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"uniform\s+application\s+to\s+participate\s+as\s+a\s+health\s*care\s+practitioner", 0.95),
            (r"north\s+carolina\s+department\s+of\s+insurance", 0.88),
            (r"areas\s+of\s+clinical\s+expertise", 0.70),
            (r"accepting\s+new\s+patients\??\s*yes\s+no\s+restrictions", 0.70),
            (r"secondary\s+office\s+address", 0.70),
        ),
    },
    {
        "key": "new_jersey_mc5",
        "label": "New Jersey MC-5 Universal Physician Application",
        "family": "new_jersey",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"new\s+jersey\s+universal\s+phy[a-z]*ician\s+application", 0.95),
            (r"non[\s-]*primary\s+care\s+specialist", 0.80),
            (r"other\s+practice\s+information\s*\(specify\s+for\s+each\s+site\)", 0.82),
            (r"years\s+associated\s+with\s+other\s+name\s+used", 0.75),
            (r"type\s+of\s+service\s+provided", 0.70),
        ),
    },
    {
        "key": "new_jersey_mc6",
        "label": "New Jersey MC-6 Physician Recredentialing Application",
        "family": "new_jersey",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"new\s+jersey\s+physician\s+recredentialing\s+application", 0.95),
            (r"tax\s+id\s+number\s+and\s+associated", 0.82),
            (r"practice\s+location\s+information\s*-\s*primary\s+office", 0.82),
            (r"corporate\s+name\s*\(if\s+different\s+from\s+name\s+above\)", 0.72),
            (r"non-english\s+languages\s+spoken", 0.70),
        ),
    },
    {
        "key": "new_jersey_instructions",
        "label": "New Jersey MC-5 / MC-6 Instructions",
        "family": "reference",
        "kind": "reference",
        "trust_hints": "none",
        "extractor": None,
        "patterns": _P(
            (r"information\s+for\s+using\s+and\s+completing\s+the", 0.98),
            (r"new\s+jersey\s+universal\s+phy[a-z]*ician\s+application", 0.85),
            (r"new\s+jersey\s+physician\s+recredentialing\s+application", 0.85),
            (r"\(mc-5\)\s+and\s+new\s+jersey", 0.80),
        ),
    },
    {
        "key": "illinois_standard",
        "label": "Illinois Uniform Health Care & Hospital Credentials Form",
        "family": "illinois",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"uniform\s+health\s+care\s+and\s+hospital\s+credentials\s+form", 0.95),
            (r"section\s+965\.?\s*appendix\s+a", 0.90),
            (r"chapter\s+a:\s*general\s+and\s+practice\s+information", 0.85),
            (r"section\s+k\.?\s*primary\s+site\s+information", 0.82),
            (r"section\s+l\.?\s*primary\s+site\s+tax\s+information", 0.82),
            (r"state\s+of\s+illinois", 0.60),
        ),
    },
    {
        "key": "illinois_recredentialing",
        "label": "Illinois Uniform Recredentialing Form",
        "family": "illinois",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"recredentialing\s+and\s+business\s+data\s+gathering\s+form", 0.96),
            (r"health\s+care\s+professional\s+recredentialing", 0.88),
            (r"section\s+h\.?\s*primary\s+site\s+information", 0.82),
            (r"section\s+i\.?\s*additional\s+site\s+information", 0.82),
            (r"state\s+of\s+illinois", 0.60),
        ),
    },
    {
        "key": "illinois_update",
        "label": "Illinois Uniform Updating Form",
        "family": "illinois",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"update\s+data\s+gathering\s+form", 0.97),
            (r"notification\s+of\s+changes", 0.88),
            (r"section\s+965\.?\s*appendix\s+c", 0.85),
            (r"state\s+of\s+illinois", 0.60),
        ),
    },
    {
        "key": "caqh_quick_reference",
        "label": "CAQH Quick Reference Guide",
        "family": "reference",
        "kind": "reference",
        "trust_hints": "none",
        "extractor": None,
        "patterns": _P(
            (r"quick\s+reference\s+guide", 0.96),
        ),
    },
    {
        "key": "oregon_application",
        "label": "Oregon Practitioner Credentialing Application",
        "family": "oregon",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"oregon\s+practitioner\s+credentialing\s+application", 0.95),
            (r"msc\s*9048(?!\s*r)", 0.88),
            (r"300[- ]?265163", 0.85),
        ),
    },
    {
        "key": "oregon_recredentialing",
        "label": "Oregon Practitioner Recredentialing Application",
        "family": "oregon",
        "kind": "provider",
        "trust_hints": "all",
        "extractor": "universal",
        "patterns": _P(
            (r"oregon\s+practitioner\s+recredentialing\s+application", 0.95),
            (r"msc\s*9048r", 0.90),
            (r"300[- ]?265500", 0.85),
            (r"oregon\s+practitioner\s+credentialing\s+application", 0.78),
        ),
    },
]

GENERIC_ENTRY: Dict[str, Any] = {
    "key": "generic",
    "label": "Generic / Auto-detect",
    "family": "generic",
    "kind": "provider",
    "trust_hints": "all",
    "extractor": "universal",
    "patterns": [],
}

_REGISTRY_BY_KEY = {e["key"]: e for e in FORM_REGISTRY}


def get_form_entry(form_type: Optional[str]) -> Dict[str, Any]:
    if form_type and form_type in _REGISTRY_BY_KEY:
        return _REGISTRY_BY_KEY[form_type]
    return GENERIC_ENTRY


def registry_choices() -> List[Dict[str, str]]:
    """Chooser options: provider forms in registry order, then generic."""
    out = [
        {"key": e["key"], "label": e["label"], "kind": e["kind"]}
        for e in FORM_REGISTRY if e["kind"] == "provider"
    ]
    out.append({"key": "generic", "label": GENERIC_ENTRY["label"], "kind": "provider"})
    return out


# ---------------------------------------------------------------------------
# Form-type detection
# ---------------------------------------------------------------------------

def detect_form_type(doc: Document) -> dict:
    """Auto-detect the form type from the document content.

    Returns dict with ``form_type``, ``confidence`` (0-1), ``input_mode``
    (text | text_scanned | handwritten | mixed), and ``detection_details``.
    """
    full_text = re.sub(r"[ \t]+", " ", doc.text).lower()
    input_mode = _detect_input_mode(doc)

    scored: List[Tuple[float, float, int, int, Dict[str, Any], List[Tuple[str, float]]]] = []
    for idx, entry in enumerate(FORM_REGISTRY):
        matched = [(raw, w) for rx, w, raw in entry["patterns"] if rx.search(full_text)]
        if not matched:
            continue
        max_w = max(w for _, w in matched)
        score = min(0.99, max_w + 0.02 * (len(matched) - 1))
        scored.append((score, max_w, len(matched), idx, entry, matched))

    # Tie-break: score, then strongest weight, then match count, then registry order.
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))

    if scored:
        score, _max_w, _count, _idx, entry, matched = scored[0]
        form_type = entry["key"]
        confidence = round(score, 3)
        matched_patterns = [{"pattern": raw, "confidence": w} for raw, w in matched]
    else:
        form_type = "generic"
        confidence = 0.3
        matched_patterns = []

    return {
        "form_type": form_type,
        "confidence": confidence,
        "input_mode": input_mode,
        "detection_details": {
            "matched_patterns": matched_patterns,
            "total_text_length": len(full_text),
            "has_native_text": any(p.has_native_text for p in doc.pages),
            "ocr_pages": doc.ocr_pages,
        },
    }


def _detect_input_mode(doc: Document) -> str:
    """Detect if document is text-based, scanned text, handwritten, or mixed."""
    total_pages = len(doc.pages)
    native_text_pages = sum(1 for p in doc.pages if p.has_native_text)
    ocr_pages = len(doc.ocr_pages)
    mixed_pages = sum(1 for p in doc.pages if p.has_native_text and p.ocr_used)
    ocr_confs = [t.conf for pg in doc.pages for t in pg.tokens if t.source.startswith("ocr")]
    avg_ocr_conf = (sum(ocr_confs) / len(ocr_confs)) if ocr_confs else None

    if native_text_pages == total_pages and ocr_pages == 0:
        return "text"
    if mixed_pages > 0 or (native_text_pages > 0 and ocr_pages > 0):
        return "mixed"
    if native_text_pages == 0 and ocr_pages > 0:
        if avg_ocr_conf is not None and avg_ocr_conf < 70:
            return "handwritten"
        return "text_scanned"
    return "text"


# ---------------------------------------------------------------------------
# Location segmentation (document-order heading / label anchors)
# ---------------------------------------------------------------------------

_LOC_FIELDS = {
    "street", "suite", "city", "state", "zip", "county", "phone", "fax",
    "email", "hours", "group_npi", "tax_id", "practice_name", "office_manager",
    "billing_contact", "back_office_phone", "site_specific_medicaid",
    "location_number", "group_name_tax", "group_number",
    # per-location questionnaire / billing details (kept only when present)
    "accepting_new_patients", "handicap_accessible", "telemedicine",
    "billing_address", "billing_city", "billing_state", "billing_zip",
    "billing_phone", "billing_fax", "billing_email",
}

# Heading-line anchors: (regex, role, number-group, forward_only).
# ``number`` None means the segment number is auto-assigned.  Order matters:
# the first match on a line wins, so more specific patterns come first.
# ``forward_only`` headings only switch segments forward (primary -> ... ->
# covering); every other heading is authoritative and always switches, so a
# shuffled page order (e.g. a "SECONDARY" page printed before the "PRIMARY"
# page) still resolves to the right segments.  The generic "Practice Location
# Information" line stays forward-only because TX repeats it as a per-attachment
# instruction ("... - continued", "Please answer ...").
_HEADING_ANCHORS: List[Tuple[re.Pattern, str, Optional[int], bool]] = [
    # CAQH / KAPER Section 4 primary (NOT the "- Page N of 5" supplemental bundles).
    (re.compile(r"\bsection\s+4\s+practice\s+location\s+information\b(?!\s*[-\u2013]\s*page)", re.I), "primary", None, False),
    # "SECTION <letter> … primary/additional site" — KAPER uses K/M/I, the IL
    # Appendix uses H (primary) / I (additional); accept any single letter.
    # The lookahead skips the companion "… SITE TAX INFORMATION" sections (IL
    # Appendix L/N), which carry tax IDs, not practice addresses.
    (re.compile(r"\bsection\s+[a-z]\b.*\bprimary\s+site\b(?!\s*tax)", re.I), "primary", None, False),
    (re.compile(r"\bsection\s+[a-z]\b.*\badditional\s+site\b(?!\s*tax)", re.I), "additional", None, False),
    (re.compile(r"\bprimary\s+practice\s+location\b", re.I), "primary", None, False),
    (re.compile(r"\bprimary\s+practice\b(?!s)", re.I), "primary", None, False),
    (re.compile(r"\b(?:second|2nd)\s+practice\s+location\b", re.I), "secondary", None, False),
    (re.compile(r"\bthird\s+practice\s+location\b", re.I), "additional", 3, False),
    (re.compile(r"\bfourth\s+practice\s+location\b", re.I), "additional", 4, False),
    (re.compile(r"\bfifth\s+practice\s+location\b", re.I), "additional", 5, False),
    (re.compile(r"\b(?:additional|other)\s+practice\s+locations?\b", re.I), "additional", None, False),
    (re.compile(r"\b(?:additional|other)\s+office\s+address\b", re.I), "additional", None, False),
    (re.compile(r"\bprimary\s+office\s+address\b", re.I), "primary", None, False),
    (re.compile(r"\bsecondary\s+office\s+address\b", re.I), "secondary", None, False),
    (re.compile(r"^\s*primary\s+office\s*$", re.I), "primary", None, False),
    (re.compile(r"^\s*secondary\s+office\s*$", re.I), "secondary", None, False),
    (re.compile(r"\bpractice\s+location\s+information\s*[-\u2013]\s*primary\s+office\b", re.I), "primary", None, False),
    # Generic section head — forward-only (repeated on TX attachment pages).
    (re.compile(r"\bpractice\s+location\s+information\b", re.I), "primary", None, True),
]

# A section/chapter/part heading that is not location-related closes the current
# location segment so later pages cannot pollute it.
_SECTION_BREAK_RE = re.compile(
    r"^\s*(?:section|chapter|part)\s+(?:[0-9]+|[ivxlc]+|[a-z])\b"
    r"(?!.*(?:practice\s+location|site\s+information|office\s+information))",
    re.I,
)
_ROMAN_BREAK_RE = re.compile(r"^\s*[IVX]{1,4}\.\s+[A-Z]")

# Instructional sentences that merely *mention* a section name ("Please check
# this box and complete and submit Attachment F if you have other practice
# locations.") must not be treated as real headings/anchors.  The guard looks
# at the text BEFORE the match: a heading whose prefix is clean is real even
# when a parenthetical instruction follows ("5. Primary Office Address (If you
# maintain more than one office, ...)").
_HEADING_BOILERPLATE = re.compile(
    r"\b(?:please|check\s+(?:this|all|here)|submit|complete\s+and|"
    r"if\s+you\s+have|make\s+copies|photocopy|additional\s+sheet|"
    r"specify|indicate\s+the|note\s*:|use\s+the|refer\s+to|see\s+attached|"
    r"list\s+each|answer\s+the\s+following|following\s+questions|"
    r"please\s+answer|for\s+each\s+practice\s+location|as\s+necessary)\b",
    re.I,
)

_ROLE_RANK = {"primary": 0, "secondary": 1, "additional": 2, "covering": 3}


def _role_rank(role: str) -> int:
    return _ROLE_RANK.get(role, 99)


def _anchor_from_label(label_text: str, obs: Optional[Observation] = None):
    """Derive a (role, number) anchor from a label (and optional observation)."""
    lbl = (label_text or "").lower()
    # A location_number observation carries its own number in the value.
    if obs is not None and obs.field == "location_number":
        m = re.search(r"(\d+)", obs.value or "")
        if m:
            return ("additional", int(m.group(1)))
    m = re.search(r"covering\s+location\s*#?\s*(\d+)", lbl)
    if m:
        return ("covering", int(m.group(1)))
    if "covering" in lbl:
        return ("covering", None)
    if "secondary" in lbl:
        return ("secondary", None)
    if "different from primary" not in lbl and re.search(r"\bprimary\b", lbl):
        return ("primary", None)
    if "additional" in lbl or re.search(r"\bother\b[^:]{0,30}(office|practice|location|site)", lbl):
        m2 = re.search(r"#\s*(\d+)", lbl)
        return ("additional", int(m2.group(1)) if m2 else None)
    return None


def _line_bands(line: Line) -> List[Tuple[str, float, float]]:
    """Split a (possibly interleaved) visual line into y-band texts.

    Line clustering can merge two printed rows whose y-ranges overlap, which
    shuffles words mid-phrase ("Practice make copies of Location pages 6-7 as
    Information necessary.").  Regrouping tokens into 4pt y-bands restores the
    original reading order for heading detection.
    """
    if not line.tokens:
        return []
    bands: Dict[int, List[Token]] = {}
    for tok in line.tokens:
        bands.setdefault(round(tok.y0 / 4.0), []).append(tok)
    out: List[Tuple[str, float, float]] = []
    for key in sorted(bands):
        toks = sorted(bands[key], key=lambda t: t.x0)
        text = " ".join(t.text for t in toks).strip()
        if text:
            out.append((text, min(t.y0 for t in toks), min(t.x0 for t in toks)))
    return out


def _segment_locations(doc: Document, observations: List[Observation]) -> "OrderedDict[str, Dict[str, Any]]":
    """Group location-scoped observations into segments using doc-order anchors.

    Returns an OrderedDict of ``key -> {role, number, observations, pages}``.
    """
    steps: List[Tuple[int, float, float, int, str, Any]] = []

    # Heading / break events from lines (per y-band so interleaved rows are
    # read as their original printed phrases).
    for page in doc.pages:
        for li, line in enumerate(page.lines):
            matched_heading = False
            for band_text, band_y, band_x in _line_bands(line):
                text = band_text.strip()
                if not text:
                    continue
                for rx, role, numgrp, fwd_only in _HEADING_ANCHORS:
                    m = rx.search(text)
                    if not m:
                        continue
                    # Instructional boilerplate BEFORE the match means the
                    # sentence merely mentions a section name ("...submit
                    # Attachment F if you have other practice locations.") —
                    # not a real heading.  A clean prefix keeps the heading
                    # valid when a parenthetical instruction follows.
                    if _HEADING_BOILERPLATE.search(text[:m.start()]):
                        break
                    num: Optional[int] = None
                    if numgrp is not None and m.lastindex:
                        try:
                            num = int(m.group(numgrp))
                        except (ValueError, IndexError, TypeError):
                            num = None
                    steps.append((page.number, band_y, band_x, 0, "heading",
                                  (role, num, fwd_only)))
                    matched_heading = True
                    break
                if matched_heading:
                    break
                if _SECTION_BREAK_RE.match(text) or _ROMAN_BREAK_RE.match(text):
                    steps.append((page.number, band_y, band_x, 0, "break", None))
                    matched_heading = True
                    break

    # Observation events (label anchors are resolved during processing).
    for obs in observations:
        steps.append((obs.page, obs.y0, obs.x0, 1, "obs", obs))

    steps.sort(key=lambda s: (s[0], s[1], s[2], s[3]))

    segments: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    auto_num = 0

    def _ensure(role: str, number: Optional[int]) -> str:
        nonlocal auto_num
        if role in ("additional", "covering"):
            if number is None:
                auto_num += 1
                number = auto_num
            key = f"{role}_{number}"
        else:
            key = role
        if key not in segments:
            segments[key] = {"role": role, "number": number, "observations": [], "pages": set()}
        return key

    current: Optional[str] = None
    for _pg, _y, _x, _kind_ord, kind, payload in steps:
        if kind == "heading":
            role, num, fwd_only = payload
            # Specific role headings are authoritative and always switch, so a
            # shuffled page order still resolves correctly.  Generic headings
            # (TX "Practice Location Information - continued") move forward
            # only; numbered segments always switch.
            if current is None or num is not None or not fwd_only:
                current = _ensure(role, num)
            else:
                new_rank = _role_rank(role)
                cur_rank = _role_rank(segments[current]["role"])
                if new_rank > cur_rank:
                    current = _ensure(role, num)
        elif kind == "break":
            current = None
        else:
            obs: Observation = payload
            if obs.field not in _LOC_FIELDS:
                continue
            anchor = _anchor_from_label(obs.label_text, obs)
            if anchor is not None:
                role, num = anchor
                cur_rank = _role_rank(segments[current]["role"]) if current else -1
                new_rank = _role_rank(role)
                # Headings already switched us; label anchors only move forward
                # (or to a distinctly numbered additional/covering segment).
                if current is None or new_rank > cur_rank or (role in ("additional", "covering") and num is not None):
                    current = _ensure(role, num)
            if current is not None:
                segments[current]["observations"].append(obs)
                segments[current]["pages"].add(obs.page)

    return segments


# ---------------------------------------------------------------------------
# Value selection helpers
# ---------------------------------------------------------------------------

_METHOD_RANK = {"same_line": 0, "widget_hint": 0, "below": 1, "above": 2}

# Preference used by the universal extractor's value picker.  An AcroForm
# field-name hint is the most authoritative signal (a filled widget's value is
# also rendered as appearance-stream text, which can duplicate a same-line
# read), so widget_hint beats same_line, which beats below/above.
_PICK_METHOD_PREF = {"widget_hint": 0, "same_line": 1, "below": 2, "above": 3}


def _pick_best(cands: List[Observation]) -> Optional[Observation]:
    if not cands:
        return None
    return min(cands, key=lambda o: (
        _PICK_METHOD_PREF.get(o.method, 4), -o.confidence, o.page, o.y0, o.x0))


def _looks_like_address_or_practice(val: str) -> bool:
    """Return True if the value looks like an address or practice name rather
    than a medical specialty.  Used to filter out location bleed into specialty
    fields (e.g., LA form additional locations)."""
    v = val.strip()
    if not v:
        return False
    # Contains a street number (starts with digits)
    if re.match(r"^\d+\s", v):
        return True
    # Contains a comma-separated address pattern with zip code
    if "," in v and re.search(r"\b\d{5}\b", v):
        return True
    # Contains "Practice Name, Street Address City" pattern (1 comma, then street address)
    # e.g., "Lakeside Community Clinic, 88 Harbor Point Road Springfield"
    if "," in v:
        after_comma = v.split(",", 1)[1].strip()
        # Check if after comma contains a street address (number + street name + street type)
        # Pattern: number followed by words ending in a street type
        if re.search(r"\d+\s+.*\b(?:Drive|Road|Rd|Street|St|Avenue|Ave|Boulevard|Blvd|Parkway|Point|Center|Centre|Lane|Ln|Way|Circle|Cir)\b", after_comma, re.I):
            return True
    # Contains "Suite" or "Apt" followed by number/letter
    if re.search(r"\b[Ss]uite\s+[A-Za-z0-9\-]+", v) or re.search(r"\b[Aa]pt\s+[A-Za-z0-9\-]+", v):
        return True
    # Contains "Medical Center", "Hospital", "Clinic" followed by address-like pattern
    if re.search(r"\b(?:Medical Center|Hospital|Clinic)\b.*,\s*\d+\s+.*\b(?:Drive|Road|Rd|Street|St|Avenue|Ave|Boulevard|Blvd|Parkway|Point|Center|Centre|Lane|Ln|Way|Circle|Cir)\b", v, re.I):
        return True
    return False


# ---------------------------------------------------------------------------
# Person-name resolution
# ---------------------------------------------------------------------------

def _name_email_signals(fields: Dict[str, Any]) -> Tuple[str, str]:
    """Expected (first, last) name from a personal email local-part.

    ``m.ellison@…`` -> ("m", "ellison"); ``office@…`` -> no signal.
    """
    email = str(fields.get("email") or "")
    m = re.search(r"([A-Za-z][A-Za-z.\-_]*)@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", email)
    if not m:
        return "", ""
    parts = [p for p in re.split(r"[._\-]", m.group(1)) if p and not p.isdigit()]
    if len(parts) >= 2:
        return parts[0].lower(), parts[-1].lower()
    if len(parts) == 1 and len(parts[0]) == 1:
        return parts[0].lower(), ""
    return "", ""


def _parse_combined_sources(by_field: Dict[str, List[Observation]]) -> List[Tuple[int, Dict[str, str]]]:
    """Parse ``person_name`` observations (running headers, signature lines).

    Organization names are not identities.  A running header or signature line
    that repeats the practice / group / corporate name ("Hill Country
    Orthopedic Associates, PA") would otherwise parse as a person (first
    "Hill", last "Associates", credential "PA") and — carrying a credential —
    sort ahead of the real signature, out-signalling the true surname.  Any
    person_name observation that matches a practice/org name is skipped.
    """
    def _norm(v: object) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[.,;]", "", str(v or "").lower())).strip()

    org_values: List[str] = []
    for f in ("practice_name", "group_corporate_name", "group_name_tax"):
        for o in by_field.get(f, []):
            nv = _norm(o.value)
            if len(nv) >= 6:
                org_values.append(nv)

    parsed: List[Tuple[int, Dict[str, str]]] = []
    for o in by_field.get("person_name", []):
        nv = _norm(o.value)
        if nv and any(nv == ov
                      or (len(nv) >= 8 and nv in ov)
                      or (len(ov) >= 8 and ov in nv)
                      for ov in org_values):
            continue
        p = parse_combined_name(o.value)
        if p.get("firstName") and p.get("lastName"):
            parsed.append((o.page, p))
    parsed.sort(key=lambda pp: (0 if pp[1].get("credentials") else 1, pp[0]))
    return parsed


def _matches_name(value: str, signal: str) -> bool:
    if not signal or not value:
        return False
    v = value.lower().strip(",.")
    toks = re.split(r"[\s,;]+", v)
    if signal in toks or v == signal:
        return True
    # Single-initial signal ("m.ellison@…" -> "m") matches a first-name token
    # starting with that initial.
    if len(signal) == 1 and any(t.startswith(signal) for t in toks if t):
        return True
    return False


def _select_last(cands: List[Observation], signal: str) -> Optional[Observation]:
    if not cands:
        return None
    if signal:
        matching = [o for o in cands if _matches_name(o.value, signal)]
        if matching:
            # Among signal matches, prefer the authoritative method (a clean
            # widget/labeled value beats a bled combined-row observation).
            return _pick_best(matching)
    return _pick_best(cands)


def _select_first(cands: List[Observation], last_chosen: Optional[Observation],
                  signal: str) -> Optional[Observation]:
    if not cands:
        return None
    pool = cands
    if last_chosen is not None:
        # A first name sharing the page of the confirmed last name comes from
        # the identity block; deep-document names (reference lists) do not.
        same_page = [o for o in cands if o.page == last_chosen.page]
        if same_page:
            pool = same_page
    if signal:
        matching = [o for o in pool if _matches_name(o.value, signal)]
        if matching:
            return _pick_best(matching)
    return _pick_best(pool)


def _resolve_names(by_field: Dict[str, List[Observation]], fields: Dict[str, Any]) -> None:
    """Resolve first/last/middle (and degree from credentials) in place.

    Labelled-column observations win, but personal-email and combined-name
    (signature / running-header) signals filter out contaminants such as
    reference-list names.  When no labelled columns exist (flattened IL
    Appendix A/B), the combined-name parse supplies the identity.
    """
    first_c = [o for o in by_field.get("first_name", []) if o.value]
    last_c = [o for o in by_field.get("last_name", []) if o.value]
    mid_c = [o for o in by_field.get("middle_name", []) if o.value]

    sig_first, sig_last = _name_email_signals(fields)
    combined = _parse_combined_sources(by_field)
    comb = combined[0][1] if combined else None
    # Only comma-structured / credentialed combined-name lines are trusted as
    # identity signals; bare "Last First Middle" runs are order-ambiguous.
    if comb and comb.get("reliable"):
        if not sig_last:
            sig_last = comb["lastName"].lower()
        if not sig_first:
            sig_first = comb["firstName"].lower()

    last_obs = _select_last(last_c, sig_last)
    # A labelled last name that contradicts the personal-email/signature
    # signal while a reliable combined-name line matches it is bleed from
    # another section (e.g. education "Residency") — drop it and let the
    # combined name fill the field.
    if (last_obs is not None and comb and comb.get("reliable") and sig_last
            and not _matches_name(last_obs.value, sig_last)
            and _matches_name(comb.get("lastName", ""), sig_last)):
        last_obs = None
    # A last-name observation made purely of practice-name words
    # ("Cardiology Associates" / "Associates, P.C." bled from "Heartland
    # Cardiology Associates, P.C.") is contamination, not an identity.
    # Two+ meaningful words must ALL appear in the practice name, so a real
    # surname shared with a practice ("Smith" of "Smith Family Practice")
    # survives.
    if last_obs is not None:
        practice = " ".join(
            str(fields.get(k) or "") for k in
            ("practice_name", "group_corporate_name", "group_name_tax"))
        practice_words = {w for w in re.split(r"\W+", practice.lower()) if w}
        wds = [w for w in re.split(r"\W+", last_obs.value.lower())
               if len(w) >= 4 and w not in {"pc", "inc", "llc", "pllc", "pa"}]
        if (len(wds) >= 2 and len(practice_words) >= 3
                and all(w in practice_words for w in wds)):
            last_obs = None
    first_obs = _select_first(first_c, last_obs, sig_first)
    # A lone surname token anchored to a "Physician Name" field completes
    # the identity when the (Last) column produced nothing clean.
    if last_obs is None and first_obs is not None:
        for o in by_field.get("person_name", []):
            v = o.value.strip()
            if (v and o.page == first_obs.page and len(v) >= 3
                    and re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]+", v)
                    and v.lower() not in _NAME_STOPWORDS
                    and not _looks_like_name_code(v)):
                last_obs = o
                break
    # NJ MC-6 layout: the "(Last)" caption is mis-aligned with the value row,
    # so the surname is captured as a person_name observation sitting on the
    # first-name row, while the labelled last_name is multi-word bleed from a
    # lower "Corporate Name" row ("Hill Country Orthopedic Associates" ->
    # "Country Orthopedic").  When the labelled last name is on a different
    # row than the first name and is a multi-word fragment, prefer the
    # same-row person_name surname.
    if (last_obs is not None and first_obs is not None
            and last_obs.page == first_obs.page
            and abs(last_obs.y0 - first_obs.y0) > 15
            and len(last_obs.value.split()) >= 2):
        for o in by_field.get("person_name", []):
            v = o.value.strip()
            if (v and o.page == first_obs.page and abs(o.y0 - first_obs.y0) <= 6
                    and " " not in v and v[0].isupper() and len(v) >= 3
                    and re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]+", v)
                    and v.lower() not in _NAME_STOPWORDS
                    and not _looks_like_name_code(v)):
                last_obs = o
                break
    if first_obs is not None:
        fields["first_name"] = first_obs.value
    if last_obs is not None:
        fields["last_name"] = last_obs.value
    if mid_c and last_obs is not None:
        same_page = [o for o in mid_c if o.page == last_obs.page]
        if same_page:
            mid_c = same_page
    mid_obs = _pick_best(mid_c)
    if mid_obs is not None:
        fields["middle_name"] = mid_obs.value

    # Fallback to the combined-name parse when labelled columns are absent.
    if comb and comb.get("reliable"):
        if first_obs is None and comb.get("firstName"):
            fields["first_name"] = comb["firstName"]
        if last_obs is None and comb.get("lastName"):
            fields["last_name"] = comb["lastName"]
        if mid_obs is None and comb.get("middleName"):
            fields["middle_name"] = comb["middleName"]
        if not fields.get("degree") and comb.get("credentials"):
            fields["degree"] = comb["credentials"]


_LOCATION_OUT_FIELDS = [
    "street", "suite", "city", "state", "zip", "county", "phone", "fax",
    "email", "hours", "group_npi", "tax_id", "practice_name", "office_manager",
    "billing_contact", "street_number",
    # questionnaire / billing details, emitted per location only when present
    "accepting_new_patients", "handicap_accessible", "telemedicine",
    "billing_address", "billing_city", "billing_state", "billing_zip",
    "billing_phone", "billing_fax", "billing_email",
]


def _fold_street_number(loc: Dict[str, Any]) -> None:
    """Prepend the CAQH-style NUMBER column ("1200") to the STREET column."""
    num = loc.pop("street_number", None)
    if num and loc.get("street") and not str(loc["street"]).startswith(str(num)):
        loc["street"] = f"{num} {loc['street']}"


def _pick_in_segment(cands: List[Observation],
                     field: str = "",
                     is_fallback: bool = False) -> Optional[Observation]:
    """Pick a location value: earliest page in the segment wins, then method
    preference.  Location data follows its anchor heading, so a later section
    with inline values (work-history "ADDRESS" rows) must not override the
    location block that opened the segment.

    A house-numbered street always beats a prose fragment ("Medical Building"
    or "Industry standards for employment gaps…" bled from a hospital name or
    an FAQ page cannot be the street while "5820 West 112th Street" is a
    candidate), in every segment.

    In a *real* segment the page order is otherwise trusted as-is: the
    segmenter already scoped the observations, and the correct value is
    normally the earliest one (TX/LHL234 keeps its inline "KS" over a later
    junk caption "IN"; IL-A keeps its inline "Overland Park" over p27's
    "Days").

    In the unsegmented *fallback* (no address-core segment anywhere, so every
    observation in the document is pooled) one more filter runs before the
    ordering, because there is no scope to protect us from cover-page junk:
    inline-address observations (the fallback parser for flattened "City, ST
    ZIP" rows) lose to any caption-anchored observation — a form-publisher
    letterhead ("Oklahoma City, OK 73102", OK/ODH606 p1/p3) must not beat the
    provider's real captioned address on p4/p5."""
    if not cands:
        return None
    if field == "street":
        numbered = [o for o in cands
                    if re.match(r"\d", (o.value or "").strip())]
        if numbered:
            cands = numbered
        # "… Office Street Address" is the physical practice location; a
        # sibling "… Office Mailing Address (if different)" is the billing /
        # mail drop and must not win the practice street.  MS Exhibit A put
        # both on one row ("5820 West 112th Street" | "8700 State Line Road")
        # and the mailing column won by 1pt of y.  Only demote the mailing
        # label when a street label is actually competing.
        def _street_label(o: Observation) -> bool:
            lab = (o.label_text or "").lower()
            return "mailing" not in lab and "street" in lab
        street_labs = [o for o in cands if _street_label(o)]
        if street_labs and any("mailing" in (o.label_text or "").lower()
                               for o in cands):
            cands = street_labs
    if is_fallback:
        non_inline = [o for o in cands
                      if (o.label_text or "") != "inline address"]
        if non_inline:
            cands = non_inline
    return min(cands, key=lambda o: (
        o.page, _PICK_METHOD_PREF.get(o.method, 4), -o.confidence, o.y0, o.x0))


def _build_location(key: str, seg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in seg["observations"]:
        by_field[obs.field].append(obs)
    loc: Dict[str, Any] = {
        "role": seg["role"],
        "location_number": seg.get("number"),
        "pages": sorted(seg["pages"]),
    }
    has_data = False
    confs: List[float] = []
    is_fallback = bool(seg.get("fallback"))
    for field in _LOCATION_OUT_FIELDS:
        best = _pick_in_segment(by_field.get(field, []), field, is_fallback)
        if best is not None and best.value:
            loc[field] = best.value
            has_data = True
            confs.append(best.confidence)
    if not has_data:
        return None
    _fold_street_number(loc)

    # --- LA form suite/city bleed fix ---
    # The LA form has adjacent Suite/City columns; the Suite "below" observation
    # often captures the City value (e.g., "Springfield" instead of "210").
    # If suite value equals the city value (case-insensitive), it's a bleed.
    # Also if suite contains a state abbreviation, it's a bleed.
    suite_val = loc.get("suite", "")
    city_val = loc.get("city", "")
    street_val = loc.get("street", "")
    suite_is_bleed = False
    if suite_val and city_val and suite_val.strip().lower() == city_val.strip().lower():
        suite_is_bleed = True
    elif suite_val and re.search(r"\b[A-Z]{2}\b", suite_val):
        suite_is_bleed = True

    if suite_is_bleed:
        loc["suite"] = ""
        # Extract suite from street if present (e.g., "123 Main St, Suite 210")
        m = re.search(r"\b[Ss]uite\s+([A-Za-z0-9\-]+)", street_val)
        if m:
            loc["suite"] = m.group(1)
            # Remove the suite part from street for clean output
            loc["street"] = re.sub(r"\s*,?\s*[Ss]uite\s+[A-Za-z0-9\-]+", "", street_val).strip()

    # Also clean up city if it has trailing state abbreviation
    if city_val:
        # Remove trailing state abbreviation from city (e.g., "Springfield IL" -> "Springfield")
        loc["city"] = re.sub(r"\s+[A-Z]{2}$", "", city_val).strip()

    # Require a real address core so "N/A" fragments and heading bleed never
    # become locations of their own.  The core must have a street OR (city AND state)
    # to avoid accepting garbage like city="Nights" or city="SEND GENERAL".
    core = loc.get("street") or (loc.get("city") and loc.get("state"))
    if not core:
        return None

    # Additional validation: reject locations with clearly garbage city values
    garbage_cities = {"nights", "send general", "beeper number", "of medicine",
                      "primary admitting facility", "health in primary care"}
    if loc.get("city", "").strip().lower() in garbage_cities:
        return None

    loc["group_npis"] = [loc["group_npi"]] if loc.get("group_npi") else []
    loc["confidence"] = round(sum(confs) / len(confs), 3) if confs else 0.8
    loc["low_confidence"] = any(o.low_confidence for o in seg["observations"])
    return loc


# Scalar provider fields collected globally (allowlist superset).
_GLOBAL_FIELDS = [
    "first_name", "last_name", "middle_name", "suffix",
    "other_first_name", "other_last_name", "other_middle_name",
    "degree", "dob", "gender", "ssn",
    "individual_npi", "group_npi", "caqh_id",
    "tax_id", "individual_tax_id", "group_tax_id", "primary_tax_id",
    "medicaid_id", "medicare_id", "dea_number", "upin",
    "license_number", "license_state", "license_expiration_date",
    "license_status_code", "license_type", "license_issue_date",
    "primary_specialty", "secondary_specialty", "specialty", "taxonomy",
    "board_name", "board_expiration_date",
    "practice_name", "group_name_tax", "group_corporate_name",
    "office_manager", "billing_contact",
    "email", "phone", "fax", "website", "person_name",
    "accepting_new_patients",
    "handicap_accessible", "accessibility_features",
    "parking_accessible", "entrance_accessible", "restroom_accessible",
    "exam_room_accessible", "elevator_accessible", "ramp_accessible",
    "telemedicine", "teledentistry",
    "billing_address", "billing_address_line2", "billing_city", "billing_state",
    "billing_zip", "billing_country", "billing_phone", "billing_fax",
    "billing_email", "billing_contact_title", "w9_billing_address", "w9_name",
]


def _build_global_fields(observations: List[Observation], locations: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    fields: Dict[str, Any] = {}
    for field in _GLOBAL_FIELDS:
        cands = by_field.get(field, [])
        # Filter out address-like observations for specialty fields before picking
        if field in ("specialty", "primary_specialty", "secondary_specialty"):
            cands = [o for o in cands if not _looks_like_address_or_practice(o.value or "")]
        best = _pick_best(cands)
        if best is not None and best.value:
            fields[field] = best.value
        # Specialty fragments: a reference/colleague table can split "Internal
        # Medicine" into "Internal" and win on method rank; prefer the full
        # multi-word value at near-equal confidence.
        if field in ("specialty", "primary_specialty", "secondary_specialty"):
            if best is not None and best.value and len(cands) > 1:
                alt = None
                for o in cands:
                    if o is best or not o.value:
                        continue
                    if (o.confidence >= best.confidence - 0.05
                            and len(o.value.split()) > len(best.value.split())
                            and (alt is None
                                 or len(o.value.split()) > len(alt.value.split()))):
                        alt = o
                if alt is not None:
                    fields[field] = alt.value

    # Fallback: if generic "specialty" is empty or looks like a practice name,
    # but "primary_specialty" is set and valid, use primary_specialty.
    # This handles cases where additional location blocks bleed practice names
    # into the generic specialty field (e.g., LA form).
    primary_spec = fields.get("primary_specialty", "")
    generic_spec = fields.get("specialty", "")
    if primary_spec:
        if not generic_spec or _looks_like_address_or_practice(generic_spec):
            fields["specialty"] = primary_spec
        else:
            # Also catch practice names that don't have address patterns but contain
            # practice/organization keywords (Institute, Clinic, Hospital, Group, etc.)
            practice_keywords = ["institute", "clinic", "hospital", "group", "associates",
                                 "center", "centre", "medical", "health", "partners",
                                 "physicians", "practice", "llc", "pllc", "pa", "pc"]
            if any(kw in generic_spec.lower() for kw in practice_keywords):
                # But don't override if generic_spec looks like a valid specialty
                # (e.g., "Sports Medicine" contains "medicine" but is a specialty)
                specialty_keywords = ["medicine", "surgery", "psychiatry", "cardiology",
                                      "neurology", "oncology", "pediatrics", "radiology",
                                      "pathology", "anesthesiology", "emergency",
                                      "family", "internal", "obstetrics", "gynecology",
                                      "orthopedic", "dermatology", "ophthalmology",
                                      "urology", "ent", "allergy", "immunology",
                                      "rheumatology", "endocrinology", "gastroenterology",
                                      "pulmonology", "nephrology", "hematology"]
                is_valid_specialty = any(kw in generic_spec.lower() for kw in specialty_keywords)
                if not is_valid_specialty:
                    fields["specialty"] = primary_spec

    # Resolve the person identity robustly (labels + email/combined-name
    # signals) before composing display names.
    _resolve_names(by_field, fields)

    # Compose names (display name is First + Last, matching the legacy output;
    # middle/suffix remain separate fields).
    first = fields.get("first_name", "")
    last = fields.get("last_name", "")
    if first or last:
        full = " ".join(p for p in (first, last) if p)
        fields.setdefault("provider_name", full)
        fields.setdefault("full_name", full)
        fields.setdefault("npi", fields.get("individual_npi", ""))
        fields.setdefault("npi_1", fields.get("individual_npi", ""))
    # AKA / alias from other-name parts.
    other_parts = [fields.get("other_first_name", ""), fields.get("other_middle_name", ""),
                   fields.get("other_last_name", "")]
    other_name = " ".join(p for p in other_parts if p)
    if other_name and not fields.get("alias_name"):
        fields["alias_name"] = other_name
        fields["aka"] = other_name

    # Inherit a global practice name into locations that lack one.
    g_pn = fields.get("practice_name")
    if g_pn:
        for loc in locations:
            if not loc.get("practice_name"):
                loc["practice_name"] = g_pn
    return fields


# ---------------------------------------------------------------------------
# Universal extractor
# ---------------------------------------------------------------------------

def _extract_universal(doc: Document, observations: List[Observation],
                       form_key: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    segments = _segment_locations(doc, observations)
    locations: List[Dict[str, Any]] = []
    for key, seg in segments.items():
        loc = _build_location(key, seg)
        if loc is not None:
            locations.append(loc)

    # Fallback: no anchors at all — treat the first location values as primary.
    if not locations:
        by_field: Dict[str, List[Observation]] = defaultdict(list)
        for obs in observations:
            if obs.field in _LOC_FIELDS:
                by_field[obs.field].append(obs)
        if by_field:
            seg = {"role": "primary", "number": None,
                   "observations": [o for f in by_field.values() for o in f],
                   "pages": {o.page for f in by_field.values() for o in f},
                   "fallback": True}
            loc = _build_location("primary", seg)
            if loc is not None:
                locations.append(loc)

    fields = _build_global_fields(observations, locations)
    return {"fields": fields, "locations": locations}


# ---------------------------------------------------------------------------
# NH CAQH Provider Data Form extractor (2-page scanned form)
# ---------------------------------------------------------------------------

def _extract_nh(doc: Document, observations: List[Observation],
                form_key: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: Optional[List[str]] = None) -> Optional[str]:
        L = by_field.get(f, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else None

    def best_obs(f: str) -> Optional[str]:
        L = by_field.get(f, [])
        if not L:
            return None
        return max(L, key=lambda o: o.confidence).value

    def best_by_method(f: str) -> Optional[str]:
        """Prefer same_line/widget, then below, then above (NH values sit below captions)."""
        L = by_field.get(f, [])
        if not L:
            return None
        return min(L, key=lambda o: (_METHOD_RANK.get(o.method, 3), -o.confidence)).value

    first_name = _first_obs("first_name", ["same_line", "widget_hint"])
    last_name = _first_obs("last_name", ["same_line", "widget_hint"])
    middle_name = _first_obs("middle_name", ["same_line", "widget_hint"])
    provider_name = " ".join(p for p in (first_name, last_name) if p)

    # Board/Credentials (values sit BELOW captions on the NH form).
    board_name = best_by_method("board_name")
    board_expiration = best_by_method("board_expiration_date")
    if not board_expiration:
        _bobs = [o for o in by_field.get("board_name", []) if o.method == "below"] or by_field.get("board_name", [])
        if _bobs:
            _b = min(_bobs, key=lambda o: (0 if o.method == "below" else 1, -o.confidence))
            _cands = [o for o in by_field.get("license_expiration_date", [])
                      if o.page == _b.page and o.y0 >= _b.y0 - 5]
            if _cands:
                board_expiration = min(_cands, key=lambda o: o.y0).value

    fields: Dict[str, Any] = {
        "first_name": first_name,
        "last_name": last_name,
        "middle_name": middle_name,
        "suffix": _first_obs("suffix", ["same_line", "widget_hint"]),
        "dob": _first_obs("dob", ["same_line", "widget_hint"]),
        "individual_npi": _first_obs("individual_npi", ["same_line", "widget_hint"]),
        "caqh_id": _first_obs("caqh_id", ["same_line", "widget_hint"]),
        "tax_id": _first_obs("tax_id", ["same_line", "widget_hint"]),
        "medicaid_id": _first_obs("medicaid_id", ["same_line", "widget_hint"]),
        "medicare_id": _first_obs("medicare_id", ["same_line", "widget_hint"]),
        "dea_number": _first_obs("dea_number", ["same_line", "widget_hint"]),
        "license_number": _first_obs("license_number", ["same_line", "widget_hint"]),
        "license_state": _first_obs("license_state", ["same_line", "widget_hint"]),
        "license_expiration_date": _first_obs("license_expiration_date", ["same_line", "widget_hint"]),
        "degree": _first_obs("degree", ["same_line", "widget_hint"]),
        "gender": _first_obs("gender", ["same_line", "widget_hint"]),
        "practice_name": best_obs("practice_name"),
        "group_npi": _first_obs("group_npi", ["same_line", "widget_hint"]),
        "office_manager": _first_obs("office_manager", ["same_line", "widget_hint"]),
        "billing_contact": _first_obs("billing_contact", ["same_line", "widget_hint"]),
        "board_name": board_name,
        "board_expiration_date": board_expiration,
        "primary_specialty": best_by_method("primary_specialty"),
        "secondary_specialty": best_by_method("secondary_specialty"),
        "specialty": best_by_method("specialty"),
        "taxonomy": best_by_method("taxonomy"),
        "email": _first_obs("email", ["same_line", "widget_hint"]),
        "phone": _first_obs("phone", ["same_line", "widget_hint"]),
        "fax": _first_obs("fax", ["same_line", "widget_hint"]),
        "website": _first_obs("website", ["same_line", "widget_hint"]),
        "handicap_accessible": _first_obs("handicap_accessible", ["same_line", "widget_hint"]),
        "telemedicine": _first_obs("telemedicine", ["same_line", "widget_hint"]),
        "teledentistry": _first_obs("teledentistry", ["same_line", "widget_hint"]),
        "other_first_name": _first_obs("other_first_name", ["same_line", "widget_hint"]),
        "other_last_name": _first_obs("other_last_name", ["same_line", "widget_hint"]),
        "other_middle_name": _first_obs("other_middle_name", ["same_line", "widget_hint"]),
    }
    if provider_name:
        fields["provider_name"] = provider_name
        fields["full_name"] = provider_name
        fields["npi"] = fields.get("individual_npi", "")
        fields["npi_1"] = fields.get("individual_npi", "")

    # --- Locations segmented by label anchors (Primary / Secondary / Covering #n) ---
    # Only same-line/widget observations may switch segments — above/below
    # observations carry the next block's label with this block's value.
    def _anchor_key(obs):
        lbl = (obs.label_text or "").lower()
        m = re.search(r"covering\s+location\s*#?\s*(\d+)", lbl)
        if m:
            return f"covering_{m.group(1)}"
        if "secondary" in lbl:
            return "secondary"
        if "primary" in lbl:
            return "primary"
        return None

    _nh_loc_fields = ["street", "suite", "city", "state", "zip", "county",
                      "phone", "fax", "email", "hours", "group_npi"]
    segments: Dict[str, Dict[str, Any]] = {}
    _sorted_obs = sorted(observations, key=lambda o: (o.page, o.y0, o.x0))
    current_seg = None
    for obs in _sorted_obs:
        if obs.method not in ("same_line", "widget_hint"):
            continue
        if obs.field not in _nh_loc_fields and _anchor_key(obs) is None:
            continue
        ak = _anchor_key(obs)
        if ak:
            current_seg = ak
            segments.setdefault(current_seg, {})
        if obs.field in _nh_loc_fields and current_seg:
            seg = segments.setdefault(current_seg, {})
            if obs.field not in seg and obs.value:
                seg[obs.field] = obs.value
    if not segments:
        segments["primary"] = {}
        for f in _nh_loc_fields:
            v = _first_obs(f, ["same_line", "widget_hint"])
            if v:
                segments["primary"][f] = v

    locations: List[Dict[str, Any]] = []
    order = {"primary": 0, "secondary": 1}
    for key in sorted(segments, key=lambda k: (order.get(k, 50), k)):
        seg = segments[key]
        if not any(seg.values()):
            continue
        role = "covering" if key.startswith("covering") else key
        num = key.split("_")[1] if key.startswith("covering") else None
        loc = {
            "role": role,
            "location_number": num,
            "street": seg.get("street"), "suite": seg.get("suite"),
            "city": seg.get("city"), "state": seg.get("state"),
            "zip": seg.get("zip"), "county": seg.get("county"),
            "phone": seg.get("phone"), "fax": seg.get("fax"),
            "email": seg.get("email"), "hours": seg.get("hours"),
            "group_npi": seg.get("group_npi"),
            "pages": [1, 2],
            "confidence": 0.9,
            "low_confidence": False,
        }
        loc["group_npis"] = [loc["group_npi"]] if loc.get("group_npi") else []
        locations.append(loc)

    return {"fields": fields, "locations": locations}


# ---------------------------------------------------------------------------
# CAQH Provider Application extractor (43 pages, comb-row layout)
# ---------------------------------------------------------------------------

def _top_section_no(page: PageData, max_y: float = 150.0) -> Optional[int]:
    """Section number from a page-top heading line, if any."""
    for line in page.lines:
        if line.y0 > max_y:
            break
        m = re.match(r"\s*section\s+(\d+)", line.text, re.I)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                return None
    return None


def _caqh_section_pages(doc: Document) -> Dict[str, Any]:
    """Compute CAQH section page groups from heading lines (no absolute pages)."""
    sec4_start: Optional[int] = None
    supp_starts: List[int] = []
    for page in doc.pages:
        for line in page.lines:
            text = line.text.strip()
            if sec4_start is None and re.search(
                    r"section\s+4\s+practice\s+location\s+information\b(?!\s*[-\u2013]\s*page)", text, re.I):
                sec4_start = page.number
            if re.search(r"practice\s+location\s+information\s*[-\u2013]\s*page\s+1\s+of\s+5", text, re.I):
                supp_starts.append(page.number)
    supp_starts = sorted(set(supp_starts))

    total = len(doc.pages)
    personal_pages = set(range(1, sec4_start)) if sec4_start else set(range(1, total + 1))

    # Section 4 primary pages: walk from sec4_start while the page-top heading
    # is Section 4 (or absent, for continuation pages); stop at any other
    # section or at the first supplemental bundle.
    sec4_primary: set = set()
    if sec4_start:
        supp_after = [s for s in supp_starts if s > sec4_start]
        stop = supp_after[0] if supp_after else total + 1
        for p in range(sec4_start, stop):
            top = _top_section_no(doc.pages[p - 1])
            if top is not None and top != 4:
                break
            sec4_primary.add(p)

    # Supplemental bundles: each starts at a "Page 1 of 5" heading and runs
    # until the next bundle / a non-Section-4 page-top heading.
    bundles: List[Dict[str, Any]] = []
    for i, start in enumerate(supp_starts):
        next_start = supp_starts[i + 1] if i + 1 < len(supp_starts) else total + 1
        end = start
        for p in range(start, min(next_start, total + 1)):
            top = _top_section_no(doc.pages[p - 1])
            if top is not None and top != 4:
                break
            end = p
        bundles.append({"start": start, "end": end, "pages": set(range(start, end + 1))})

    return {
        "sec4_start": sec4_start,
        "personal_pages": personal_pages,
        "sec4_primary_pages": sec4_primary,
        "supp_bundles": bundles,
    }


# ---------------------------------------------------------------------------
# CAQH raw token-row helpers
#
# Several CAQH values live in *comb* layouts — one character per printed box,
# with the box captions (M / D / Y, "TAX ID", "STATE LICENSE NUMBER") sharing
# the same visual row as the entered characters.  The label-anchored
# observation pass cannot read those back reliably (it sees the caption, or a
# neighbouring column's digits), so the CAQH extractor re-reads them straight
# from the positioned tokens: group a page's tokens into visual rows by
# centre-y, then pull the characters out of a known x-window.  Everything here
# is deterministic and local; nothing leaves the machine.
# ---------------------------------------------------------------------------

def _caqh_rows(page: PageData, tol: float = 3.0) -> List[Tuple[float, List[Token]]]:
    """Group a page's tokens into visual rows by centre-y, each sorted by x."""
    toks = [t for ln in page.lines for t in ln.tokens if t.text]
    toks.sort(key=lambda t: (t.cy, t.x0))
    groups: List[List[Any]] = []
    for t in toks:
        if groups and abs(t.cy - groups[-1][0]) <= tol:
            groups[-1][1].append(t)
            groups[-1][0] = sum(u.cy for u in groups[-1][1]) / len(groups[-1][1])
        else:
            groups.append([t.cy, [t]])
    out: List[Tuple[float, List[Token]]] = []
    for cy, row in groups:
        row.sort(key=lambda t: t.x0)
        out.append((cy, row))
    return out


def _row_text(row: List[Token]) -> str:
    return " ".join(t.text for t in row)


def _row_digits(row: List[Token], xmin: float, xmax: float) -> str:
    """Concatenate single-character digit tokens that fall inside an x-window."""
    return "".join(t.text.strip() for t in row
                   if xmin <= t.x0 <= xmax and re.fullmatch(r"\d", t.text.strip()))


def _caqh_comb_date(eight: str) -> str:
    """MMDDYYYY comb characters -> MM/DD/YYYY (empty when not a real date)."""
    if not eight or len(eight) != 8 or not eight.isdigit():
        return ""
    mm, dd, yyyy = eight[:2], eight[2:4], eight[4:]
    if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31 and 1900 <= int(yyyy) <= 2100:
        return f"{mm}/{dd}/{yyyy}"
    return ""


def _caqh_code_list_map(doc: Document, heading_needle: str) -> Dict[str, str]:
    """Build ``code -> name`` from the document's own code-list pages.

    ``heading_needle`` (matched case-insensitively against the page-top text)
    selects the list pages — e.g. ``"specialty boards"`` vs ``"specialty
    codes"`` — so a board code is never resolved against the specialty list
    (CAQH reuses numbers such as 350 across both).  Each list row carries two
    columns ("code name code name"); pairing every numeric token with the
    name tokens that follow it, up to the next numeric token, recovers both
    columns from the x-sorted row.
    """
    out: Dict[str, str] = {}
    needle = heading_needle.lower()
    for page in doc.pages:
        top = " ".join(ln.text for ln in page.lines if ln.y0 < 150).lower()
        if needle not in top:
            continue
        for _cy, row in _caqh_rows(page):
            i = 0
            n = len(row)
            while i < n:
                code = row[i].text.strip()
                if re.fullmatch(r"\d{3,4}", code):
                    parts: List[str] = []
                    j = i + 1
                    while j < n and not re.fullmatch(r"\d{3,4}", row[j].text.strip()):
                        parts.append(row[j].text)
                        j += 1
                    name = " ".join(parts).strip(" ,")
                    if name and code not in out:
                        out[code] = name
                    i = j
                else:
                    i += 1
    return out


def _caqh_board_comb(doc: Document, personal_pages: set) -> Tuple[Optional[str], Optional[str]]:
    """(board code, expiration MM/DD/YYYY) from the Section-3 certifying-board row.

    The row carries the 'CERTIFYING BOARD CODE' caption, the 3-digit board
    code comb (x≈144-183) and the board-expiration comb (x≈280-402) on one
    visual line.
    """
    for page in doc.pages:
        if page.number not in personal_pages:
            continue
        for _cy, row in _caqh_rows(page):
            txt = _row_text(row).lower()
            if "certifying" not in txt or "board" not in txt:
                continue
            code = _row_digits(row, 138, 190)
            exp = _caqh_comb_date(_row_digits(row, 270, 425))
            if code or exp:
                return (code or None), (exp or None)
    return None, None


def _caqh_primary_specialty_code(doc: Document, personal_pages: set) -> Optional[str]:
    """3-digit primary-specialty code from the Section-3 specialty comb row."""
    for page in doc.pages:
        if page.number not in personal_pages:
            continue
        for _cy, row in _caqh_rows(page):
            txt = _row_text(row).lower()
            if "code" not in txt or "certifying" in txt or "board" in txt:
                continue
            if "certification" not in txt and "specialty" not in txt:
                continue
            code = _row_digits(row, 138, 190)
            if len(code) == 3:
                return code
    return None


# Friendly display names for CAQH specialty codes whose code-list wording
# differs from the credential name a provider actually uses.  Keyed by the
# document's own 3-digit code; the code-list label is the fallback.
_CAQH_SPECIALTY_DISPLAY = {
    "665": "Psychiatric Mental Health Nurse Practitioner",
}


def _caqh_tax_comb(doc: Document, pages: set) -> str:
    """EIN from the Section-4 'TAX ID' comb row (XX-XXXXXXX) when present."""
    for page in doc.pages:
        if page.number not in pages:
            continue
        for _cy, row in _caqh_rows(page):
            txt = _row_text(row).lower()
            if "tax" not in txt or "id" not in txt:
                continue
            digits = _row_digits(row, 250, 425)
            if len(digits) == 9:
                return f"{digits[:2]}-{digits[2:]}"
    return ""


_US_STATE_ABBR = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS",
    "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK",
    "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY", "DC",
}


def _caqh_state_license(doc: Document, personal_pages: set) -> Tuple[Optional[str], Optional[str]]:
    """(license number, issuing state) from the Section-1 state-license comb.

    The value row sits just above the 'STATE LICENSE NUMBER / LICENSE ISSUING
    STATE' caption row: the number comb lives at x≈113-250 and the two-letter
    issuing state at x≈356-385.  A Professional-IDs page can carry more than
    one state-license row (a home-state licence plus an additional one); the
    bottom-most row is the licence the application is filed under, so the last
    matching row wins.
    """
    result: Tuple[Optional[str], Optional[str]] = (None, None)
    for page in doc.pages:
        if page.number not in personal_pages:
            continue
        rows = _caqh_rows(page)
        for cy, row in rows:
            txt = _row_text(row).lower()
            if not ("license" in txt and "number" in txt
                    and "issuing" in txt and "state" in txt):
                continue
            for vcy, vrow in rows:
                if not (cy - 22.0 <= vcy <= cy - 6.0):
                    continue
                num_toks = [t.text.strip() for t in vrow
                            if 108 <= t.x0 <= 255
                            and re.fullmatch(r"[0-9A-Za-z\-]", t.text.strip())]
                state_toks = [t.text.strip().upper() for t in vrow
                              if 350 <= t.x0 <= 390
                              and re.fullmatch(r"[A-Za-z]", t.text.strip())]
                number = "".join(num_toks)
                state = "".join(state_toks)
                if number and state in _US_STATE_ABBR:
                    result = (number, state)
    return result


_CAQH_PLACEHOLDER_RE = re.compile(
    r"\bMMDD\b|\bYYYY\b|\bYYY\b|\bPENDING\b|follow-up|require", re.IGNORECASE)


def _caqh_placeholder_junk(value: Optional[str]) -> bool:
    """True for CAQH comb placeholders / instruction fragments (not data)."""
    if not value:
        return True
    s = value.strip()
    if not s:
        return True
    if re.fullmatch(r"[MDY\d\s.\-/]+", s):
        return True
    if _CAQH_PLACEHOLDER_RE.search(s):
        return True
    return False


def _caqh_alias_junk(value: Optional[str], first: str, middle: str,
                     last: str) -> bool:
    """True when a candidate other-name / alias is placeholder or echo junk.

    The CAQH "another name?" block carries MMDDYYYY date-of-use combs.  When
    no alias was entered the label pass can echo the legal first+middle name
    back as an other-name, or pick up a lower-case fragment of it from a comb
    row; none of those is a real alias.
    """
    if _caqh_placeholder_junk(value):
        return True
    s = str(value).strip()
    sq = re.sub(r"\s+", "", s).lower()
    fm = re.sub(r"\s+", "", (first or "") + (middle or "")).lower()
    if fm and sq == fm:
        return True
    legal = re.sub(r"\s+", "", " ".join(x for x in (first, middle, last) if x)).lower()
    if legal and s.islower() and sq in legal:
        return True
    return False


_CAQH_DAY_ORDER = ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY",
                   "FRIDAY", "SATURDAY", "SUNDAY"]
_CAQH_DAY_SET = set(_CAQH_DAY_ORDER)


def _fmt_caqh_time(digits: str, ap: str) -> str:
    """HHMM + A/P comb characters -> 'H:MM AM/PM' (empty when not a time)."""
    if len(digits) != 4 or not digits.isdigit():
        return ""
    hh, mm = int(digits[:2]), int(digits[2:])
    if not (1 <= hh <= 12) or not (0 <= mm <= 59):
        return ""
    return f"{hh}:{mm:02d} {'AM' if ap == 'A' else 'PM'}"


def _caqh_day_times(toks: List[str]) -> str:
    """One day's comb tokens -> 'start to end' (empty unless both parse)."""
    groups: List[Tuple[str, str]] = []
    cur: List[str] = []
    for t in toks:
        if re.fullmatch(r"\d", t):
            cur.append(t)
        elif t.upper() in ("A", "P"):
            if cur:
                groups.append(("".join(cur), t.upper()))
                cur = []
    if len(groups) >= 2:
        start = _fmt_caqh_time(groups[0][0], groups[0][1])
        end = _fmt_caqh_time(groups[1][0], groups[1][1])
        if start and end:
            return f"{start} to {end}"
    return ""


def _caqh_hours(doc: Document, pages: set) -> str:
    """Office hours from the CAQH day/time comb rows (one location per call).

    Each visual row carries up to two days ("MONDAY … FRIDAY …"); every day
    name starts a segment and the HHMM+A/P / HHMM+P combs that follow it are
    the open and close times.  Days with no filled comb are omitted.
    """
    found: Dict[str, str] = {}
    for page in doc.pages:
        if page.number not in pages:
            continue
        for _cy, row in _caqh_rows(page):
            day: Optional[str] = None
            seg_toks: List[str] = []
            segs: List[Tuple[str, List[str]]] = []
            for t in row:
                txt = t.text.strip()
                if txt.upper() in _CAQH_DAY_SET:
                    if day is not None:
                        segs.append((day, seg_toks))
                    day = txt.upper()
                    seg_toks = []
                elif day is not None:
                    seg_toks.append(txt)
            if day is not None:
                segs.append((day, seg_toks))
            for d, toks in segs:
                times = _caqh_day_times(toks)
                if times and d not in found:
                    found[d] = times
    if not found:
        return ""
    return "; ".join(f"{d} {found[d]}" for d in _CAQH_DAY_ORDER if d in found)


def _split_comb_letters(toks: List[Token]) -> str:
    """Re-join one-letter comb tokens, breaking words at lower->upper case."""
    toks = sorted(toks, key=lambda t: t.x0)
    if not toks:
        return ""
    out = [toks[0].text.strip()]
    for prev, cur in zip(toks, toks[1:]):
        pt, ct = prev.text.strip(), cur.text.strip()
        if len(pt) == 1 and len(ct) == 1 and pt.islower() and ct.isupper():
            out.append(" ")
        out.append(ct)
    return "".join(out).strip()


def _caqh_practice_city(doc: Document, pages: set) -> str:
    """Practice-location city from the Section-4 'CITY' comb row.

    The practice-address block sits at the top of the page, so the first
    CITY/STATE caption row is the practice one; a lower pay-to / billing block
    repeats the captions further down and must not win.  The city is typed one
    letter per comb box (and the label pass often bleeds that row into the
    street/zip above it), so the letters are re-joined at the lower-to-upper
    case word boundaries — "KansasCity" -> "Kansas City".
    """
    for page in doc.pages:
        if page.number not in pages:
            continue
        rows = _caqh_rows(page)
        for cy, row in rows:
            txt = _row_text(row)
            if not re.search(r"\bCITY\b", txt, re.I) or not re.search(r"\bSTATE\b", txt, re.I):
                continue
            state_x = None
            for t in row:
                if t.text.strip().upper().startswith("STATE"):
                    state_x = t.x0
                    break
            xmax = state_x if state_x else 440.0
            best = ""
            for vcy, vrow in rows:
                if not (cy - 16.0 <= vcy <= cy - 5.0):
                    continue
                letters = [t for t in vrow
                           if 100 <= t.x0 <= xmax
                           and re.fullmatch(r"[A-Za-z]", t.text.strip())]
                cand = _split_comb_letters(letters)
                if cand and len(cand) > len(best):
                    best = cand
            if best and len(best) >= 3 and re.fullmatch(r"[A-Za-z][A-Za-z .\-]*", best):
                return best
            break  # only the first (practice) CITY caption counts
    return ""


def _caqh_type2_npi(doc: Document, pages: set) -> str:
    """Best Type 2 (group / office) NPI on the given pages.

    The CAQH practice-location footer and the supplemental-bundle headings
    carry "… Type 2 NPI <digits>".  A heading comb can be clipped to fewer
    than ten digits; when that happens a full ten-digit value sharing the
    clipped prefix is recovered from the document prose (the continuation
    pages restate every entity's Type 2 NPI).
    """
    best = ""
    for page in doc.pages:
        if page.number not in pages:
            continue
        for line in page.lines:
            for m in re.finditer(r"Type\s*2\s*NPI[:\s]*(\d{6,10})", line.text, re.I):
                cand = m.group(1)
                if len(cand) == 10:
                    return cand
                if len(cand) > len(best):
                    best = cand
    if best and len(best) < 10:
        for m in re.finditer(r"Type\s*2\s*NPI[:\s]*(\d{10})", doc.text, re.I):
            if m.group(1).startswith(best):
                return m.group(1)
    return best if len(best) == 10 else ""


def _extract_caqh(doc: Document, observations: List[Observation],
                  form_key: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    sec = _caqh_section_pages(doc)
    personal_pages = sec["personal_pages"]
    sec4_pages = sec["sec4_primary_pages"]

    def _above_val(f: str, pages: Optional[set] = None) -> Optional[str]:
        L = by_field.get(f, [])
        if pages is not None:
            L = [o for o in L if o.page in pages]
        for o in L:
            if o.method == "above":
                return o.value
        return None

    def _above_val_pg(f: str, pages: set) -> Optional[str]:
        """Prefer widget-sourced above values, then non-printed-text above values."""
        L = [o for o in by_field.get(f, []) if o.page in pages]
        for o in L:
            if o.method == "above" and o.source == "widget":
                return o.value
        for o in L:
            if o.method == "above" and o.source != "text":
                return o.value
        return None

    def _caqh_val(f: str, pages: Optional[set] = None) -> Optional[str]:
        """CAQH value across fill styles.

        1. widget-sourced ``above`` — the half-filled comb layout;
        2. same-line — flattened fillers type the value inline with the
           caption (comb characters rendered on the caption row);
        3. non-printed ``above`` — scanned/OCR fills;
        4. any ``above``.
        """
        L = by_field.get(f, [])
        if pages is not None:
            L = [o for o in L if o.page in pages]
        for o in L:
            if o.method == "above" and o.source == "widget":
                return o.value
        for o in L:
            if o.method in ("same_line", "widget_hint"):
                return o.value
        for o in L:
            if o.method == "above" and o.source != "text":
                return o.value
        for o in L:
            if o.method == "above":
                return o.value
        return None

    # --- Person name (comb-above rows) ---
    fn = _caqh_val("first_name", personal_pages) or _caqh_val("first_name")
    ln = _caqh_val("last_name", personal_pages) or _caqh_val("last_name")
    mn = _caqh_val("middle_name", personal_pages) or _caqh_val("middle_name")
    ofn = _caqh_val("other_first_name", personal_pages) or _caqh_val("other_first_name")
    oln = _caqh_val("other_last_name", personal_pages) or _caqh_val("other_last_name")
    omn = _caqh_val("other_middle_name", personal_pages) or _caqh_val("other_middle_name")

    # Alignment: legacy half-filled CAQH renders comb values shifted one row
    # (the row above LAST NAME holds the FIRST name), while flattened fillers
    # align them correctly.  Personal-email / combined-name (signature) signals
    # decide; with no signal the legacy swap is kept.
    email_val = (_first_same_line(by_field, "email")
                 or _above_val("email", personal_pages) or _above_val("email"))
    sig_first, sig_last = _name_email_signals({"email": email_val or ""})
    combined = _parse_combined_sources(by_field)
    if combined and combined[0][1].get("reliable") and not sig_last:
        sig_last = combined[0][1]["lastName"].lower()

    if sig_last and ln is not None and _matches_name(ln, sig_last):
        first_name, last_name = (fn or ""), ln            # aligned
    elif sig_last and fn is not None and _matches_name(fn, sig_last):
        first_name, last_name = (ln or ""), fn            # shifted -> swap
    elif fn is not None and ln is not None:
        first_name, last_name = ln, fn                     # legacy default
    else:
        first_name, last_name = (fn or ""), (ln or "")
    other_first_name = oln if ofn is not None else (ofn or "")
    other_last_name = ofn if ofn is not None else (oln or "")
    middle_name = mn if mn is not None else (omn or "")
    other_middle_name = omn or ""

    # Drop placeholder / echoed "other name" values so an empty "another name?"
    # block stays empty instead of emitting MMDDYYYY combs or the legal name.
    if _caqh_alias_junk(other_first_name, first_name, middle_name, last_name):
        other_first_name = ""
    if _caqh_alias_junk(other_last_name, first_name, middle_name, last_name):
        other_last_name = ""
    if _caqh_alias_junk(other_middle_name, first_name, middle_name, last_name):
        other_middle_name = ""
    if _caqh_placeholder_junk(middle_name):
        middle_name = ""

    # AKA / alias: the "other name" comb above the legal-name rows is junk
    # unless it is a distinct (mixed-case) name.
    other_name_val = _above_val("other_name", personal_pages) or _above_val("other_name")
    if _caqh_alias_junk(other_name_val, first_name, middle_name, last_name):
        other_name_val = ""

    # --- IDs / demographics (personal section; comb/inline/above fills) ---
    caqh_id = _caqh_val("caqh_id", personal_pages) or _caqh_val("caqh_id")
    ssn = _caqh_val("ssn", personal_pages) or _caqh_val("ssn")
    individual_npi = _caqh_val("individual_npi", personal_pages) or _caqh_val("individual_npi")
    group_npi = _caqh_val("group_npi", personal_pages) or _caqh_val("group_npi")
    gender = _caqh_val("gender", personal_pages) or _caqh_val("gender")
    dob = _caqh_val("dob", personal_pages) or _caqh_val("dob")
    secondary_specialty = _caqh_val("secondary_specialty", personal_pages) or _caqh_val("secondary_specialty")
    taxonomy = _caqh_val("taxonomy", personal_pages) or _caqh_val("taxonomy")

    # --- Primary specialty: Section-3 code comb resolved through the
    # document's own specialty code list, merged with the label-anchored
    # observation.  The observation (often a training "Department/Specialty"
    # cell) wins when the two disagree; the code fills a truncated observation
    # (e.g. "Psychiatric Mental Health" -> the full PMHNP credential name). ---
    obs_specialty = _caqh_val("specialty", personal_pages) or _caqh_val("specialty")
    spec_code = _caqh_primary_specialty_code(doc, personal_pages)
    code_spec = ""
    if spec_code:
        spec_map = _caqh_code_list_map(doc, "specialty codes")
        code_spec = _CAQH_SPECIALTY_DISPLAY.get(spec_code) or spec_map.get(spec_code) or ""
    primary_specialty = _caqh_val("primary_specialty", personal_pages) or _caqh_val("primary_specialty")
    if not primary_specialty:
        if code_spec and obs_specialty:
            a, b = obs_specialty.lower(), code_spec.lower()
            if a in b:
                primary_specialty = code_spec if len(code_spec) > len(obs_specialty) else obs_specialty
            else:
                primary_specialty = obs_specialty
        else:
            primary_specialty = code_spec or obs_specialty
    # Prose fallback: the Section-3 footnote and the continuation pages
    # restate the specialty in plain text ("Primary: Interventional
    # Cardiology; …").  Used only when neither the code comb nor the label
    # pass produced a value.
    if not primary_specialty:
        m = re.search(r"\bPrimary(?:\s+specialty)?\s*:\s*([A-Z][^\n]+)", doc.text)
        if m:
            cand = re.split(r"\s+Secondary\b|\s*[;(]", m.group(1))[0].strip(" ,")
            if cand and len(cand) < 60 and not _caqh_placeholder_junk(cand):
                primary_specialty = cand
    specialty = primary_specialty or obs_specialty

    # --- Certifying board: Section-3 code comb resolved through the
    # document's own certifying-board code list, then a prose fallback
    # ("Board: ..."), then the observation.  Caption junk such as
    # "PENDING FOR" / "SELECT" is never emitted as a board name. ---
    board_code, board_exp_comb = _caqh_board_comb(doc, personal_pages)
    board_name = None
    if board_code:
        board_map = _caqh_code_list_map(doc, "specialty boards")
        if board_code in board_map:
            board_name = board_map[board_code]
            # ANCC-certified nurse practitioners carry a PMHNP-style
            # credential that the document itself states ("PMHNP-BC via
            # ANCC"); fold the acronym and credential into the board name.
            if "credentialing center" in board_name.lower():
                acronym = "".join(w[0] for w in re.findall(r"[A-Z][a-z]+", board_name))
                cred = re.search(r"\b(PMHNP(?:-[A-Za-z]+)?)\b", doc.text)
                if acronym and cred:
                    board_name = f"{board_name} ({acronym}), {cred.group(1)}"
    if not board_name:
        m = re.search(
            r"\bBoard:\s*([A-Z][A-Za-z&,/()\- ]+?)"
            r"(?:\s+cert\b|\s*,\s*cert\b|\s+initial\b|\s+expires\b|$)",
            doc.text)
        if m:
            cand = m.group(1).strip(" ,")
            if cand and cand.upper() not in ("PENDING FOR", "SELECT", "SELECT ONE"):
                board_name = cand
    if not board_name:
        cand = _caqh_val("board_name", personal_pages) or _caqh_val("board_name")
        if cand and cand.upper() not in ("PENDING FOR", "SELECT", "SELECT ONE"):
            board_name = cand
    board_expiration = (board_exp_comb
                        or _caqh_val("board_expiration_date", personal_pages)
                        or _caqh_val("board_expiration_date"))

    # --- Degree: the professional degree.  Prefer the credential that matches
    # the name suffix, otherwise the last (highest) degree in the education
    # section — never the undergraduate one when a professional degree exists. ---
    degree_obs = [o for o in by_field.get("degree", []) if o.page in personal_pages and o.value]
    degree = None
    if degree_obs:
        suffix_val = (_above_val("suffix", personal_pages) or "").strip().upper()
        match = [o for o in degree_obs if o.value.strip().upper() == suffix_val] if suffix_val else []
        if match:
            degree = match[0].value
        else:
            degree = max(degree_obs, key=lambda o: (o.page, o.y0)).value
    if not degree:
        degree = _caqh_val("degree", personal_pages) or _caqh_val("degree")
    if not degree:
        degree = _first_same_line(by_field, "degree")

    dea_number = _caqh_val("dea_number", personal_pages) or _caqh_val("dea_number")
    medicaid_id = _caqh_val("medicaid_id", personal_pages) or _caqh_val("medicaid_id")
    medicare_id = _caqh_val("medicare_id", personal_pages) or _caqh_val("medicare_id")
    upin = _caqh_val("upin", personal_pages) or _caqh_val("upin")

    # --- State licence: Section-1 "State License Number / Issuing State" comb.
    # The label pass can mis-pair the number with a neighbouring state (or a
    # residence state on another row), so the comb row is read directly. ---
    lic_number, lic_state = _caqh_state_license(doc, personal_pages)
    if not lic_number:
        lic_number = _caqh_val("license_number", personal_pages) or _caqh_val("license_number")
        lic_state = _caqh_val("license_state", personal_pages) or _caqh_val("license_state")

    fields: Dict[str, Any] = {
        "first_name": first_name or "",
        "last_name": last_name or "",
        "middle_name": middle_name or "",
        "other_first_name": other_first_name or "",
        "other_last_name": other_last_name or "",
        "other_middle_name": other_middle_name or "",
        "suffix": _above_val("suffix", personal_pages) or "",
        "email": email_val or "",
        "caqh_id": caqh_id,
        "ssn": ssn,
        "individual_npi": individual_npi,
        "group_npi": group_npi,
        "dea_number": dea_number,
        "medicaid_id": medicaid_id,
        "medicare_id": medicare_id,
        "upin": upin,
        "license_number": lic_number,
        "license_state": lic_state,
        "dob": dob,
        "gender": gender,
        "degree": degree,
        "primary_specialty": primary_specialty,
        "secondary_specialty": secondary_specialty,
        "specialty": specialty,
        "taxonomy": taxonomy,
        "board_name": board_name,
        "board_expiration_date": board_expiration,
        "alias_name": other_name_val,
        "aka": other_name_val,
        "billing_address": _above_val("billing_address"),
        "billing_address_line2": _above_val("billing_address_line2"),
        "billing_city": _above_val("billing_city"),
        "billing_state": _above_val("billing_state"),
        "billing_zip": _above_val("billing_zip"),
        "billing_country": _above_val("billing_country"),
        "billing_phone": _above_val("billing_phone"),
        "billing_contact": _above_val("billing_contact"),
        "billing_email": _above_val("billing_email"),
        "billing_contact_title": _above_val("billing_contact_title"),
        "w9_billing_address": _above_val("w9_billing_address"),
        "w9_name": _above_val("w9_name"),
    }
    if first_name or last_name:
        full = " ".join(p for p in (first_name, last_name) if p)
        fields["provider_name"] = full
        fields["full_name"] = full
        fields["npi"] = individual_npi
        fields["npi_1"] = individual_npi

    locations: List[Dict[str, Any]] = []

    # --- Section 4 primary practice location ---
    if sec4_pages:
        prim = _build_caqh_location("primary", None, sec4_pages, by_field, _caqh_val)
        if prim:
            if not prim.get("hours"):
                h = _caqh_hours(doc, sec4_pages)
                if h:
                    prim["hours"] = h
            locations.append(prim)

    # --- Supplemental LOCATION # bundles ---
    for bundle in sec["supp_bundles"]:
        loc_num = _bundle_location_number(bundle["pages"], observations, doc)
        loc = _build_caqh_location("additional", loc_num, bundle["pages"], by_field, _caqh_val)
        if loc:
            loc["location_number"] = loc_num
            if not loc.get("hours"):
                h = _caqh_hours(doc, bundle["pages"])
                if h:
                    loc["hours"] = h
            # Per-location group / office NPI from the bundle heading footer.
            if not loc.get("group_npi"):
                g = _caqh_type2_npi(doc, bundle["pages"])
                if g:
                    loc["group_npi"] = g
                    loc["group_npis"] = [g]
            locations.append(loc)

    # --- Global group / office NPI (NPI-2) from the Section-4 footer. ---
    if not fields.get("group_npi"):
        g = _caqh_type2_npi(doc, sec4_pages) or _caqh_type2_npi(doc, personal_pages)
        if g:
            fields["group_npi"] = g
    if locations and not locations[0].get("group_npi") and fields.get("group_npi"):
        locations[0]["group_npi"] = fields["group_npi"]
        locations[0]["group_npis"] = [fields["group_npi"]]

    # --- Section-4 tax-id comb fallback.  A comb-filled EIN ("4 7 3 - 9 1 -
    # 8 4 6 2") is not read back by the label pass; recover it from the TAX ID
    # row and attach it to the primary location so the resolver can assign it. ---
    comb_tax = _caqh_tax_comb(doc, sec4_pages) or _caqh_tax_comb(doc, personal_pages)
    if comb_tax and locations and not locations[0].get("tax_id"):
        locations[0]["tax_id"] = comb_tax

    # Global tax id: prefer the primary location's tax id.
    if locations:
        fields["tax_id"] = locations[0].get("tax_id") or fields.get("tax_id")
    if not fields.get("tax_id") and comb_tax:
        fields["tax_id"] = comb_tax

    # Practice-block city from the CITY comb row.  The label pass bleeds the
    # letter-comb city into the street/zip row and can fall through to a lower
    # pay-to / billing block's city ("Leawood"); the practice-row comb is the
    # authoritative one ("Overland Park", "Kansas City").
    for loc in locations:
        city = _caqh_practice_city(doc, set(loc.get("pages") or []))
        if city:
            loc["city"] = city

    return {"fields": fields, "locations": locations}


def _first_same_line(by_field: Dict[str, List[Observation]], f: str) -> Optional[str]:
    for o in by_field.get(f, []):
        if o.method in ("same_line", "widget_hint"):
            return o.value
    return None


def _bundle_location_number(pages: set, observations: List[Observation],
                            doc: Optional[Document] = None) -> Optional[int]:
    # The "LOCATION # NN" heading comb is the reliable source; the label pass
    # can read a bare "0" out of it.  Parse the single-character digits that
    # follow the "#" token on the heading row.
    if doc is not None:
        for page in doc.pages:
            if page.number not in pages:
                continue
            for _cy, row in _caqh_rows(page):
                if not any(t.text.strip().upper().startswith("LOCATION")
                           for t in row):
                    continue
                seen_hash = False
                digits: List[str] = []
                for t in row:
                    txt = t.text.strip()
                    if txt == "#":
                        seen_hash = True
                        continue
                    if seen_hash and re.fullmatch(r"\d", txt):
                        digits.append(txt)
                if digits:
                    num = int("".join(digits).lstrip("0") or "0")
                    if num > 0:
                        return num
    for obs in sorted(observations, key=lambda o: (o.page, o.y0, o.x0)):
        if obs.field == "location_number" and obs.page in pages and obs.value:
            m = re.search(r"(\d+)", obs.value)
            if m:
                return int(m.group(1))
    return None


def _build_caqh_location(role: str, number: Optional[int], pages: set,
                         by_field: Dict[str, List[Observation]],
                         pick) -> Optional[Dict[str, Any]]:
    loc: Dict[str, Any] = {"role": role, "location_number": number, "pages": sorted(pages)}
    mapping = {
        "practice_name": "practice_name",
        "street": "street", "street_number": "street_number",
        "suite": "suite", "city": "city", "state": "state",
        "zip": "zip", "phone": "phone", "fax": "fax", "email": "email",
        "hours": "hours", "group_npi": "group_npi",
        "office_manager": "office_manager", "billing_contact": "billing_contact",
        "accepting_new_patients": "accepting_new_patients",
        "handicap_accessible": "handicap_accessible",
    }
    has_data = False
    for field, out_key in mapping.items():
        v = pick(field, pages)
        if v:
            loc[out_key] = v
            has_data = True
    # Tax id: primary/individual/group tax id labels in this bundle.
    for tf in ("primary_tax_id", "tax_id", "individual_tax_id", "group_tax_id"):
        v = pick(tf, pages)
        if v:
            loc["tax_id"] = v
            has_data = True
            break
    if not has_data:
        return None
    _fold_street_number(loc)
    # Require a real address core (see _build_location).
    core = loc.get("street") or loc.get("city") or (loc.get("state") and loc.get("zip"))
    if not core:
        return None
    loc["group_npis"] = [loc["group_npi"]] if loc.get("group_npi") else []
    loc["confidence"] = 0.9
    loc["low_confidence"] = False
    return loc


# ---------------------------------------------------------------------------
# Reference documents (metadata only)
# ---------------------------------------------------------------------------

def _extract_reference(doc: Document, form_key: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    preview = re.sub(r"\s+", " ", doc.text)[:400].strip()
    return {
        "fields": {},
        "locations": [],
        "reference": {
            "title": entry.get("label", form_key),
            "page_count": len(doc.pages),
            "text_preview": preview,
        },
    }


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

def extract_form(doc: Document, form_type: Optional[str] = None) -> Dict[str, Any]:
    """Detect (or accept) the form type and extract a structured payload.

    Returns ``{form_type, label, kind, family, detection, fields, locations,
    observations, notes}``.  Reference documents return an empty ``fields`` /
    ``locations`` plus a ``reference`` metadata block.
    """
    if form_type is None:
        detection = detect_form_type(doc)
        form_type = detection["form_type"]
    else:
        detection = {
            "form_type": form_type,
            "confidence": 1.0,
            "input_mode": "manual",
            "detection_details": {"manual_override": True},
        }

    entry = get_form_entry(form_type)
    form_type = entry["key"]
    trust_hints = entry.get("trust_hints", "all")
    observations = extract_observations(doc, trust_hints=trust_hints)

    # On AcroForm PDFs the native text layer is printed form chrome (labels,
    # column captions, instructions); entered values arrive as widget tokens or
    # OCR.  Dropping text-source observations stops blank / partly-filled forms
    # from reading that chrome back as data.  Pure scans and widget-less paper
    # forms are unaffected (they have no native-text observations to drop).
    is_acroform = bool(doc.metadata and doc.metadata.get("checkboxes"))
    if is_acroform:
        observations = [o for o in observations if o.source != "text"]

    result: Dict[str, Any] = {
        "form_type": form_type,
        "label": entry.get("label", form_type),
        "kind": entry.get("kind", "provider"),
        "family": entry.get("family", "generic"),
        "detection": detection,
        "notes": [],
    }

    if entry.get("kind") == "reference":
        result.update(_extract_reference(doc, form_type, entry))
        result["observations"] = []
        return result

    extractor = entry.get("extractor", "universal")
    if extractor == "nh":
        payload = _extract_nh(doc, observations, form_type, entry)
    elif extractor == "caqh":
        payload = _extract_caqh(doc, observations, form_type, entry)
    else:
        payload = _extract_universal(doc, observations, form_type, entry)

    result.update(payload)
    result["observations"] = observations
    return result


def extract_provider_data(
    doc: Document,
    form_type: Optional[str] = None,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper: flat provider fields + detection + locations.

    Tax-ID filtering is handled by :func:`extractor.resolver.resolve_provider`;
    this function returns the unfiltered extraction.
    """
    extraction = extract_form(doc, form_type=form_type)
    result: Dict[str, Any] = dict(extraction.get("fields") or {})
    result["form_type"] = extraction["form_type"]
    result["kind"] = extraction.get("kind", "provider")
    result["detection"] = extraction.get("detection", {})
    result["locations"] = extraction.get("locations", [])
    if extraction.get("reference"):
        result["reference"] = extraction["reference"]
    return result