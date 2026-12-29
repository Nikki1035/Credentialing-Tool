"""Label-anchored, layout-aware field observation extraction.

The extractor never relies on fixed page coordinates.  It finds canonical
labels in the positioned text layer and reads a value from one of four places:

* on the same visual line, to the right of the label (cut at the next label)
* above the label (caption rows such as CAQH comb boxes and IL blocks)
* below the label (label above its entry line)
* inside an AcroForm widget whose field-name hint identifies the field

Every observation keeps its source, page, geometry, method and a confidence
score so the form profiles and resolver can make contextual choices and the UI
can show evidence for low-confidence handwritten values.
"""
from __future__ import annotations

import contextvars
import math
import re
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

from .labels import FIELD_PATTERNS, boundary_regex, field_regex
from .models import Document, Line, PageData, Token
from .normalize import (
    CHECKBOX_CHARS,
    US_STATES,
    clean_value,
    digits_only,
    extract_all_npis,
    extract_comb_date,
    extract_date,
    extract_email,
    extract_npi_any,
    extract_phone_labeled,
    extract_tax_id,
    extract_zip,
    normalize_state,
)


# ---------------------------------------------------------------------------
# Observation model
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    field: str
    value: str
    raw: str
    page: int
    confidence: float
    method: str  # same_line | above | below | widget_hint
    label_text: str
    source: str  # text | widget | ocr | ocr_ink | synthetic
    x0: float
    y0: float
    x1: float
    y1: float
    line_index: int = 0
    hint: str = ""
    label_x0: float = 0.0
    label_y0: float = 0.0
    low_confidence: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(float(self.confidence), 3)
        for k in ("x0", "y0", "x1", "y1", "label_x0", "label_y0"):
            d[k] = round(float(d[k]), 1)
        return d


@dataclass
class _LabelHit:
    field: str
    start: int
    end: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


# ---------------------------------------------------------------------------
# Normalisation / validators per canonical field
# ---------------------------------------------------------------------------

_CAPTION_WORDS = {
    "last", "first", "middle", "name", "names", "other", "suffix", "mi", "m.i.",
    "degree", "street", "city", "county", "state", "zip", "code", "number",
    "telephone", "phone", "fax", "email", "e-mail", "date", "birth", "gender",
    "male", "female", "yes", "no", "please", "print", "list", "all", "used",
    "their", "dates", "use", "below", "signature", "applicant", "provider",
    "practitioner", "physician", "home", "address", "tax", "id", "npi",
    "license", "credentialing", "information", "section", "form", "office",
    "manager", "administrator", "contact", "column", "see", "above", "not",
    "write", "instructions", "initials", "type", "group", "practice", "clinic",
    "business", "building", "suite", "apt", "unit", "floor", "room", "select",
    "enter", "complete", "attach", "required", "response", "specialty",
    "taxonomy", "practitioners", "primary", "secondary", "individual",
    "medicare", "medicaid", "caqh", "location", "site", "hours", "operation",
    "billing", "number:", "last first mi", "last first mi degree",
    # additional caption vocabulary (2026 form expansion)
    "sex", "mailing", "preferred", "pager", "answering", "service", "mobile",
    "cell", "daytime", "alternate", "emergency", "language", "languages",
    "non", "english", "staff", "coordinator", "correspondence", "website",
    "ecfmg", "upa", "dea", "maiden", "place", "race", "ethnicity",
    "voluntary", "citizenship", "years", "associated", "former", "effective",
    "recertification", "certified", "certification", "board", "covering",
    "continued", "page", "personal", "professional", "specify", "describe",
}

_BOILERPLATE = re.compile(
    r"\b(?:please|complete|enter|provide|attach|specify|if yes|if no|"
    r"see instructions|do not|must be|required response|list each|"
    r"check here|check all|use the|refer to|as it appears|"
    r"use both lines|no response|will be considered|"
    r"found on page|code list|do not abbreviate|"
    r"not apply|leave blank|fill in|mark all|write instructions|"
    r"if applicable|if different|if you have|if not applicable|"
    r"name of|type of|number of|date of|give the|list the|"
    r"see attached|see cv|attach|additional sheets?|photocopy|"
    r"examples include|i\.e\.|e\.g\.|etc\.|continued|page \d|"
    r"important|note:|instructions?|mandatory|optional response)\b",
    re.IGNORECASE,
)

# A time-of-day pattern that distinguishes real office hours from printed day
# labels ("Monday Tuesday Wednesday ..." has no digits/times).
_TIME_PATTERN = re.compile(r"\d{1,2}\s*[:.]\s*\d{2}|\d{1,2}\s*(?:am|pm)\b|\b24\s*(?:hour|hr)", re.I)

_STREET_WORDS = re.compile(
    r"\b(?:st|street|ave|avenue|blvd|boulevard|rd|road|dr|drive|ln|lane|way|"
    r"ct|court|pl|place|cir|circle|pkwy|parkway|hwy|highway|ter|terrace|"
    r"box|suite|ste|apt|unit|floor|fl|bldg|building)\b",
    re.IGNORECASE,
)

_DAYS_OR_TIME = re.compile(
    r"\b(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|sunday|am|pm|a\.m\.|p\.m\.|"
    r"open|closed|24|hours?)\b|\d{1,2}\s*[:.]\s*\d{2}",
    re.IGNORECASE,
)

_TAXONOMY_RE = re.compile(r"\b[0-9]{3}[A-Z][0-9]{5}[A-Z]\b")
# Real codes like "207RI0011X" (Interventional Cardiology) carry letters in
# the middle; the all-digit case is filtered separately (that is an NPI).
_TAXONOMY_LOOSE_RE = re.compile(r"\b[0-9]{3}[A-Z0-9]{5,6}[A-Z0-9]\b")


def _strip_edges(value: str) -> str:
    s = value.strip()
    s = s.lstrip(CHECKBOX_CHARS + " \t")
    s = re.sub(r"^[\s:;,\-–—=#*|/\\]+", "", s)
    s = re.sub(r"[\s:;,\-–—=#*|/\\]+$", "", s)
    return s.strip()


def _word_set(text: str) -> set[str]:
    return {w.strip(".,:;()[]").lower() for w in re.findall(r"[A-Za-z][A-Za-z.'\-]*", text)}


def _looks_like_caption(text: str) -> bool:
    words = _word_set(text)
    if not words:
        return False
    caption_hits = sum(1 for w in words if w in _CAPTION_WORDS)
    return caption_hits >= max(2, math.ceil(len(words) * 0.6))


def _has_boilerplate(text: str) -> bool:
    return bool(_BOILERPLATE.search(text))


def _is_chrome_caption(text: str) -> bool:
    """True when *text* looks like printed form chrome rather than an entered
    value: an option list ("MD, DO, DC, MSW"), an ALL-CAPS caption phrase that
    contains caption vocabulary, or a run of printed column headings."""
    s = (text or "").strip()
    if not s:
        return False
    # Values containing digits are rarely option lists (office hours, addresses,
    # ID numbers all carry digits) — never chrome-reject those here.
    has_digit = bool(re.search(r"\d", s))
    toks = [t for t in re.split(r"[\s,;/]+", s) if t.strip(".,:;")]
    # Option list: many short tokens that are caption words / all-caps.
    # Credential tokens (MD, DO, DNP, PMHNP-BC, …) do NOT count — a name like
    # "Jessica L. Tran, DNP, PMHNP-BC" is not an option list.
    if len(toks) >= 3 and not has_digit:
        cap_hits = 0
        for t in toks:
            tt = t.strip(".,:;")
            if tt.lower() in _CAPTION_WORDS:
                cap_hits += 1
            elif tt.isupper() and _norm_cred_token(tt) not in _NAME_CREDS:
                cap_hits += 1
        if cap_hits >= max(2, math.ceil(len(toks) * 0.6)):
            return True
    # ALL-CAPS multi-word phrase carrying caption vocabulary.
    letters = re.findall(r"[A-Za-z]+", s)
    if len(letters) >= 2 and s.upper() == s and any(
            w.lower() in _CAPTION_WORDS for w in letters):
        return True
    return False


def _clean_name_value(raw: str, field: str, trust: bool = False) -> str:
    s = _strip_edges(clean_value(raw, 120))
    if not s:
        return ""
    # Cut off obvious caption fragments if OCR merged the next row.
    s = re.split(r"\s{2,}", s)[0].strip()
    if re.search(r"\d", s) or "@" in s or ":" in s or "?" in s or "!" in s:
        return ""
    if not trust:
        if _has_boilerplate(s) or _looks_like_caption(s) or _is_chrome_caption(s):
            return ""
        # Reject printed headings / all-caps code fragments misread as names.
        if _looks_like_name_code(s):
            return ""
        if any(w.strip(".,;:").lower() in _HEADING_WORDS for w in s.split()):
            return ""
        # Reject instruction fragments containing function words.
        if any(w.strip(".,;:").lower() in _NAME_STOPWORDS for w in s.split()):
            return ""
    # Placeholder answers ("None" under an AKA column) are never names.
    if _is_placeholder(s):
        return ""
    # Bare two-letter state codes bled from address lines ("KS") are not
    # first/middle names.  (Restricted to first/middle: "MA" is a real
    # surname and must survive in last_name.)
    if field in ("first_name", "middle_name"):
        bare2 = s.strip(".,;:")
        if len(bare2) == 2 and bare2.upper() in US_STATES:
            return ""
    words = s.split()
    if field == "middle_name":
        max_words = 1
    elif field in ("last_name", "other_last_name"):
        # A 3+ word "surname" is a left-aligned name run bled from the whole
        # identity block, not a surname.
        max_words = 2
    else:
        max_words = 4
    if len(words) > max_words:
        return ""
    allowed = re.compile(r"^[A-Za-z][A-Za-z'’\-\.]*(?:,)?$")
    cleaned_words: list[str] = []
    for w in words:
        w2 = w.strip(",;:")
        if not w2:
            continue
        # Trailing initials / suffixes like "M." or "III" are allowed.
        if not allowed.match(w2):
            return ""
        if w2.strip(".").lower() in _CAPTION_WORDS:
            return ""
        cleaned_words.append(w2)
    if not cleaned_words:
        return ""
    # A lone credential token ("MD") bled from the degree column is not a
    # first/middle name (last names like "Ma" must survive, so last_name is
    # exempt from the single-token rejection).  Multi-token names keep
    # trailing credentials stripped — including last_name ("Ellison MD" ->
    # "Ellison"): the degree is not part of any name.
    from .normalize import is_credential
    if len(cleaned_words) == 1 and field in ("first_name", "middle_name") \
            and is_credential(cleaned_words[0].strip(".")):
        return ""
    while len(cleaned_words) > 1 and is_credential(cleaned_words[-1].strip(".,")):
        cleaned_words.pop()
    if not cleaned_words:
        return ""
    if field == "middle_name" and len(cleaned_words) == 1 and len(cleaned_words[0]) > 1:
        # A full middle name is fine too.
        pass
    return " ".join(cleaned_words).strip(",")


def _valid_id_text(raw: str, *, max_len: int = 30) -> str:
    s = _strip_edges(clean_value(raw, 80))
    if not s:
        return ""
    if _has_boilerplate(s):
        return ""
    # Keep the leading id-like token(s), dropping trailing prose.
    s = re.split(r"\s{2,}", s)[0]
    words = s.split()
    if len(words) > 1:
        # A leading ID-shaped token followed by prose/stamp text
        # ("FE7394810 CONFIDENTIAL INFORMATION") is the value plus noise:
        # keep just the ID token.  A trailing letter run of 4+ disqualifies
        # ("3-digit" is chrome, not an id).
        first = words[0].strip(".,-:")
        if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-/]{2,29}", first)
                and re.search(r"\d", first)
                and not re.search(r"[A-Za-z]{4}$", first)
                and first.upper() not in {"N/A", "NA", "NONE", "NULL"}):
            s = first
        # Allow spaced ids such as "MD.321456" split by OCR, but reject prose.
        elif any(len(w.strip(".,-")) > 5 and w.strip(".,-").isalpha() for w in words):
            return ""
        elif len(words) > 3:
            return ""
        # Never glue a placeholder answer onto an id ("N/A 06/30/2027 X"
        # must not become "N/A06/30/2027X").
        elif any(w.strip(".,-:").upper() in {"N/A", "NA", "NONE", "NULL"} for w in words):
            return ""
        else:
            s = "".join(words)
    s = s.strip(".,;:-/")
    s = re.sub(r"^(?:no\.?|number|#)\s*[:#]?\s*", "", s, flags=re.IGNORECASE)
    if not s or len(s) > max_len:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-/]*", s):
        return ""
    if not re.search(r"\d", s):
        return ""
    # Date-range contamination ("01-01-2026-12-31-2026") is not an id.
    if re.search(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", s):
        return ""
    if s.upper() in {"NONE", "N/A", "NA", "NULL"}:
        return ""
    return s


def _clean_city_county(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 70))
    s = s.strip(".,;")
    # No US place name is shorter than 4 characters; a 2-3 char "city" is a
    # caption-row fragment ("City te Zip Code" typos, "City of" bleed).
    if not s or len(s) < 4 or len(s) > 50:
        return ""
    if re.search(r"\d", s) or "@" in s or ":" in s:
        return ""
    if _has_boilerplate(s) or _looks_like_caption(s):
        return ""
    if not re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]*(?:\s+[A-Za-z][A-Za-z.'’\-]*){0,4}", s):
        return ""
    if s.upper() in US_STATES and len(s) == 2:
        return ""
    # Generic words that are not places.
    if s.lower() in {"city", "county", "state", "zip", "code", "name", "address",
                     "phone", "telephone", "fax", "email", "none", "same", "above",
                     "suite", "street", "number", "building", "apt", "unit", "po"}:
        return ""
    if s.lower() in _CAPTION_WORDS:
        return ""
    # Placeholder answers and printed option text ("None - no accreditations
    # listed", "Decline to state") are not place names.
    if _is_placeholder(s) or re.search(r"\bdecline\s+to\b", s, re.I):
        return ""
    # Form-chrome fragments bled from instruction rows ("provider relate that
    # to does creden- not") are not place names.
    if re.search(r"\b(?:provider|providers|creden\w*|relate|credentialing)\b", s, re.I):
        return ""
    # Role / form-vocabulary words are never place names — catches caption and
    # signature-block bleed ("Administrator Sarah Bennett", "Restrictions").
    if re.search(r"\b(?:administrator|manager|management|office|director|coordinator|"
                 r"nurse|staff|contact|restrictions?|medical|graduate|certificate|"
                 r"commission|specialty|education|experience|history|hours|"
                 r"patient|patients|languages?|written|spoken|hospital|university|"
                 r"college|school)\b", s, re.I):
        return ""
    return s


_PLACEHOLDER_RE = re.compile(
    r"^(n\s*/\s*a|na|none|null|not\s+applicable|same(\s+as\s+\w*){0,3}|no)\b",
    re.IGNORECASE,
)
_PLACEHOLDER_TAIL_RE = re.compile(r"\b(n\s*/\s*a|na|none|null)\s*$", re.IGNORECASE)


def _is_placeholder(s: str) -> bool:
    """True for 'N/A', 'None - no additional site', 'Same as above', …"""
    t = s.strip()
    return bool(_PLACEHOLDER_RE.match(t) or _PLACEHOLDER_TAIL_RE.search(t))


def _clean_street(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 180))
    if not s or len(s) < 4 or len(s) > 170:
        return ""
    if _has_boilerplate(s):
        return ""
    if _is_placeholder(s):
        return ""
    if not re.search(r"[A-Za-z]{2,}", s):
        return ""
    if ":" in s or "@" in s or "?" in s:
        return ""
    if re.search(r"\b(?:telephone|fax|group\s+npi|street\s+address)\b", s, re.I):
        return ""
    if re.search(r"\b(?:yes|no)\b.{0,3}\b(?:yes|no)\b", s, re.I):
        return ""
    if _looks_like_caption(s) and not re.search(r"\d", s):
        return ""
    # Office-hours bleed ("8AM-5PM 8AM-5PM Closed Closed") is not an address.
    _time_toks = re.findall(r"\b\d{1,2}\s*(?:AM|PM)\b|\b\d{1,2}[:.]\d{2}\s*(?:AM|PM)?\b|\b(?:AM|PM|Closed|Open)\b", s, re.I)
    _alpha_toks = [w for w in re.findall(r"[A-Za-z]{2,}", s) if w.lower() not in {"am", "pm", "closed", "open", "mon", "tue", "wed", "thu", "fri", "sat", "sun"}]
    if len(_time_toks) >= 2 and len(_alpha_toks) <= 2:
        return ""
    has_digit = bool(re.search(r"\d", s))
    has_street_word = bool(_STREET_WORDS.search(s))
    if not (has_digit or has_street_word or "p.o." in s.lower() or "po box" in s.lower()):
        return ""
    return s.strip(" ,;")


def _clean_plain_text(raw: str, *, max_len: int = 140, trust: bool = False) -> str:
    s = _strip_edges(clean_value(raw, max_len + 40))
    if not s or len(s) < 2 or len(s) > max_len:
        return ""
    if ":" in s or "?" in s:
        return ""
    if _is_placeholder(s):
        return ""
    # Widget-sourced values are authoritative entered data; do not caption-
    # reject them (a practice named "… Primary Clinic" is legitimate).
    if not trust and (_has_boilerplate(s) or _looks_like_caption(s) or _is_chrome_caption(s)):
        return ""
    if not re.search(r"[A-Za-z]", s):
        return ""
    alnum = sum(ch.isalnum() for ch in s)
    if alnum < max(2, int(len(s) * 0.45)):
        return ""
    return s


# Printed section/heading vocabulary that never forms part of a person name.
# Used to reject column headings and instruction fragments misread as names.
_HEADING_WORDS = {
    "hospital", "affiliations", "affiliation", "director", "blank", "follow",
    "oregon", "information", "section", "personal", "professional", "education",
    "training", "experience", "history", "references", "reference", "licensure",
    "certification", "certifications", "credentials", "practice", "employment",
    "clinic", "group", "business", "name", "address", "phone", "fax", "email",
    "specialty", "boards", "board", "license", "licensing", "demographic",
    "demographics", "identifying", "data", "general", "additional", "other",
    "recertification", "credentialing", "application", "provider", "practitioner",
    "physician", "continued", "page", "date", "number", "type", "service",
}


def _looks_like_name_code(s: str) -> bool:
    """True for all-caps abbreviation runs like "CNP NP" or "MD FACC"."""
    toks = [t for t in re.split(r"\s+", s.strip()) if t]
    if len(toks) < 2:
        return False
    return all(re.fullmatch(r"[A-Z]{2,6}", t) for t in toks)


# Credential tokens recognised inside combined practitioner-name lines.
_NAME_CREDS = {
    "MD", "DO", "DPM", "DC", "DDS", "DMD", "PHD", "PSYD", "EDD", "DNP", "DSC",
    "MSW", "LCSW", "LMSW", "LICSW", "MFT", "LMFT", "LPC", "LPCC", "MS", "MED",
    "MSC", "MPH", "MBA", "MPA", "MHA", "RN", "BSN", "MSN", "APRN", "NP", "FNP",
    "AGNP", "PMHNP", "CNS", "CRNA", "CNM", "PA", "PAC", "OD", "AUD", "DVM",
    "PHARMD", "RPH", "JD", "FACC", "FAAP", "FACP", "ABFM", "ABPS", "ANCC",
    # hyphenated / compound forms as normalised by _norm_cred_token
    "PMHNPBC", "FNPBC", "MDPHD", "DPMDC", "BCBA", "RNFA", "CNP", "FNP-C",
}


def _norm_cred_token(tok: str) -> str:
    return re.sub(r"[^A-Z]", "", tok.upper())


def _is_cred_segment(seg: str) -> bool:
    toks = [t for t in re.split(r"[\s,;./]+", seg) if t]
    if not toks:
        return False
    return all(_norm_cred_token(t) in _NAME_CREDS for t in toks)


def parse_combined_name(raw: str) -> dict:
    """Parse a combined practitioner-name line into its parts.

    Handles the layouts seen across the credentialing forms:
      ``Maya R. Ellison, MD``        (First MI Last, Credential)
      ``Ellison, Maya R - MD``       (Last, First MI - Credential)
      ``Ellison, Maya R, MD``        (Last, First MI, Credential)
      ``Jessica L. Tran, DNP, PMHNP-BC``
    Returns ``{firstName, middleName, lastName, credentials, fullName}`` with
    empty strings when the value does not look like a person name.
    """
    out = {"firstName": "", "middleName": "", "lastName": "",
           "credentials": "", "fullName": "", "reliable": False}
    text = clean_value(raw, 140)
    if not text or re.search(r"\d{3,}", text) or "@" in text:
        return out
    segs = [s.strip(" .;-") for s in re.split(r",|\s+[-–—]\s+", text)]
    segs = [s for s in segs if s]
    if not segs:
        return out
    creds: list[str] = []
    while len(segs) > 1 and _is_cred_segment(segs[-1]):
        creds = [t for t in re.split(r"[\s,;./]+", segs.pop()) if t] + creds
    if not segs:
        return out
    # Drop placeholder tokens (maiden-name "None", etc.).
    segs = [s for s in segs if s.strip(".,").lower() not in {"none", "n/a", "na", "null"}]
    if not segs:
        return out
    name_toks: list[str] = []
    for s in segs:
        name_toks.extend(t for t in s.split() if t)
    # Reject heading/junk fragments ("Health Care ... Form", stopword runs).
    for t in name_toks:
        tl = t.strip(".,;:").lower()
        if tl in _HEADING_WORDS or tl in _NAME_STOPWORDS:
            return out
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]*,?", t) for t in name_toks):
        return out
    # Trailing generational suffix.
    suffix = ""
    if name_toks and name_toks[-1].strip(",").upper().strip(".") in {"JR", "SR", "II", "III", "IV", "V"}:
        suffix = name_toks.pop().strip(",").upper()

    first = middle = last = ""
    if len(segs) >= 2 and len(segs[0].split()) == 1:
        # "Ellison | Maya R" -> Last, First [MI]
        last = segs[0]
        rest = segs[1].split()
        first = rest[0] if rest else ""
        middle = " ".join(rest[1:]) if len(rest) > 1 else ""
    else:
        # "Maya R. Ellison" / "Maya R. Ellison Extra" -> First [MI...] Last
        toks = name_toks
        if len(toks) == 1:
            last = toks[0]
        elif len(toks) == 2:
            first, last = toks[0], toks[1]
        else:
            first, last = toks[0], toks[-1]
            middle = " ".join(toks[1:-1])
    if not (first or last):
        return out
    out.update({
        "firstName": first.strip(",."),
        "middleName": middle.strip(",."),
        "lastName": last.strip(",."),
        "credentials": ", ".join(creds),
        "fullName": " ".join(p for p in (first, middle, last, suffix) if p),
        # A bare "Last First Middle" run (NC/TX/OK value rows) is order-
        # ambiguous; only comma-structured or credentialled lines are trusted
        # as identity signals.
        "reliable": bool(creds) or "," in text,
    })
    return out


# Function words that never form part of a person name.  A "name" value that
# contains one is an instruction fragment misread from a paper form
# (e.g. "completed fully or clearly").
_NAME_STOPWORDS = {
    "or", "and", "the", "of", "to", "in", "for", "is", "are", "was", "were",
    "been", "being", "would", "should", "must", "than", "then", "when", "where",
    "which", "whom", "whose", "this", "that", "those", "these", "with", "without",
    "into", "onto", "upon", "per", "via", "aka", "also", "such", "other",
}


def _clean_hours(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 170))
    if not s or len(s) < 3:
        return ""
    if _has_boilerplate(s) or _looks_like_caption(s) or _is_chrome_caption(s):
        return ""
    if not _DAYS_OR_TIME.search(s):
        return ""
    if not re.search(r"[A-Za-z]", s):
        return ""
    # Real office hours contain a time ("8:00 AM", "9-5") or "24 hour"; a bare
    # run of printed day names ("Monday Tuesday Wednesday ...") does not.
    if not _TIME_PATTERN.search(s) and not re.search(r"\d", s):
        return ""
    return s


def _clean_specialty(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 120))
    if not s:
        return ""
    code = _TAXONOMY_RE.search(s.upper())
    if code:
        s = (s[:code.start()] + " " + s[code.end():]).strip(" ,;-")
    # Printed option text bleeds in ("Family Medicine Decline to state"); the
    # typed answer always precedes the option list.
    s = re.sub(r"\bDecline\s+to\b.*$", "", s, flags=re.I).strip(" ,;-")
    if not s:
        return ""
    if _is_placeholder(s):
        return ""
    if _has_boilerplate(s):
        return ""
    # Education/training table chrome and code-list instructions bleeding in
    # from neighbouring captions ("From/To Restrictions", "associated 3-digit
    # code", "Educational Council for Foreign Graduates").
    if re.search(r"\b(?:from\s*/\s*to|restrictions?|digit|associated|council|foreign)\b",
                 s, re.I):
        return ""
    if re.search(r"\b(?:taxonomy|practitioners?|secondary\s+specialt(?:y|ies)|"
                 r"primary\s+specialt(?:y|ies)|specialt(?:y|ies))\b", s, re.I):
        return ""
    # Practice-type checkbox options ("Group Single"/"Group Multi"/"Solo") and
    # processing-chrome ("RESPONSE MAY CAUSE PROCESSING DELAYS AND REQUIRE
    # FOLLOW-UP", "in the space provided") are never a specialty answer.
    if s.lower() in {"group single", "group multi", "solo", "single", "multi",
                     "group", "specialty group", "single specialty group",
                     "multi-specialty group"}:
        return ""
    if re.search(r"\b(?:response|delays?|require|follow-?up|processing|provided)\b",
                 s, re.I):
        return ""
    # Instruction-sentence chrome ("listed in the directory under this
    # specialty", "by your professional liability insurance", "on the
    # attached form located", "is to be noted", "including if", "COLLEAGUE",
    # "to own, operate, manage, or participate") is never a specialty.
    if re.search(r"\b(?:under\s+this|insurance|liability|coverage|submit\w*|"
                 r"attached|noted|identifiers|including|colleagues?|operate|"
                 r"participate|manage|own|sub|located|forms?|codes?|"
                 r"additional|attended|dates?|locations?|who|whom|whose|"
                 r"your|you|his|her|him|their|physicians?|covering|partner|"
                 r"hospital[\s-]based|obtain|verificat\w*|either|every)\b",
                 s, re.I):
        return ""
    # Office-hours day names bled from an adjacent hours column.
    if re.search(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|"
                 r"sunday)\b", s, re.I):
        return ""
    # An internal sentence period means the value is stitched-together
    # instruction prose ("practice locations. Vasquez"), not a specialty.
    if re.search(r"\.\s", s):
        return ""
    # A lone function word is not a specialty; neither is a value that
    # STARTS with one ("and hospital …") or carries a person-name initial
    # ("Elena M. Vasquez" bled from a reference list).
    _FN_WORDS = {"and", "or", "the", "of", "to", "in", "for", "with",
                 "is", "are", "be", "by", "at", "on", "as", "an",
                 "including", "not", "if"}
    if s.lower() in _FN_WORDS or s.lower().split()[0] in _FN_WORDS:
        return ""
    if re.search(r"\b[A-Za-z]\.\s", s):
        return ""
    # Education-table column chrome ("Post-Graduate Education Institution
    # Name", "Institution Your Program Director") is never a specialty.
    if re.search(r"\b(?:institution|post-?graduate|undergraduate|curricul\w*|vitae|"
                 r"program\s+(?:name|director))\b", s, re.I):
        return ""
    # Disciplinary-questionnaire chrome ("dismissed, arbitrated",
    # "declined or not") is never a specialty.
    if re.search(r"\b(?:dismissed|arbitrat\w*|declined|resign\w*|terminat\w*|"
                 r"suspend\w*|sanction\w*|reprimand\w*|probation|revocation|"
                 r"investigat\w*)\b", s, re.I):
        return ""
    if re.search(r"\b(?:accepting|existing|patients?|gender|limitations?|panel|open|closed|"
                 r"hours|phone|fax|email|address|city|state|zip|county|yes|no|"
                 r"male|female|only|physician\s*only)\b", s, re.I):
        return ""
    # Reject section/boilerplate fragments that leak in from above-caption rows.
    if ":" in s or "?" in s:
        return ""
    if re.search(r"\b(?:section|continued|page|personal|information|location|boards?|"
                 r"certified|certification|expiration|date|number|subspecialty|"
                 r"specify|describe|check|listed)\b", s, re.I):
        return ""
    if re.search(r"\b(?:code|pages?|lists?|population|treat|internship|residency|"
                 r"fellowship|other|applicable)\b", s, re.I):
        return ""
    if s.lower() in {"section", "continued", "section k", "section h", "section i"}:
        return ""
    if _looks_like_caption(s):
        return ""
    if not re.search(r"[A-Za-z]{3,}", s):
        return ""
    if re.search(r"@|\d{4,}", s):
        return ""
    if len(s) > 90:
        return ""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 &/(),.'’\-]*", s):
        return ""
    return s.strip(" ,;-")


def _clean_taxonomy(raw: str) -> str:
    s = clean_value(raw, 80).upper()
    m = _TAXONOMY_RE.search(s)
    if m:
        return m.group(0)
    m = _TAXONOMY_LOOSE_RE.search(s)
    # A real taxonomy code always contains letters; an all-digit 10-run is an
    # NPI that bled in from the adjacent identifier column.
    if m and re.search(r"[A-Z]", m.group(0)):
        return m.group(0)
    return ""


def _clean_short_code(raw: str, max_len: int = 24) -> str:
    s = _strip_edges(clean_value(raw, 60))
    if not s:
        return ""
    s = s.strip(" .,;:-")
    if len(s) > max_len:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-/ ]{0,%d}" % (max_len - 1), s):
        return ""
    return s


def _clean_number(raw: str) -> str:
    s = clean_value(raw, 40)
    m = re.search(r"\b(\d{1,3}[A-Za-z]?)\b", s)
    return m.group(1) if m else ""


def normalize_field_value(field: str, raw: object, label_text: str = "",
                          trust: bool = False) -> str:
    """Validate and normalise one field value.  Returns "" if implausible.

    ``trust=True`` is used for authoritative widget-hint values: caption and
    boilerplate rejection is skipped (an entered practice named "… Primary
    Clinic" must not be discarded as a caption).
    """
    if raw is None:
        return ""
    text = clean_value(raw, 320)
    if not text:
        return ""
    # Strip a leading separator left by the label.
    text = re.sub(r"^[\s:;,\-–—=#*|/\\]+", "", text).strip()
    if not text:
        return ""

    if field in {"first_name", "last_name", "middle_name", "other_first_name",
                 "other_last_name", "other_middle_name", "office_manager",
                 "billing_contact", "provider_name"}:
        if field in {"office_manager", "billing_contact", "provider_name"}:
            return _clean_contact_name(text, trust=trust)
        return _clean_name_value(text, field, trust=trust)

    if field in {"individual_npi", "group_npi"}:
        npis = extract_all_npis(text)
        if not npis:
            return ""
        if field == "group_npi":
            return ", ".join(npis)
        return npis[0]

    if field in {"tax_id", "individual_tax_id", "group_tax_id", "primary_tax_id", "tax_id_other"}:
        return extract_tax_id(text)

    if field == "caqh_id":
        digits = digits_only(text)
        if 5 <= len(digits) <= 12:
            return digits
        return ""

    if field in {"medicare_id", "medicaid_id", "license_number", "dea_number", "upin", "site_specific_medicaid"}:
        return _valid_id_text(text, max_len=30)

    if field in {"license_state", "dea_state", "medicaid_state"}:
        return normalize_state(text)

    if field in {"license_status_code", "license_type"}:
        v = _clean_short_code(text, max_len=12)
        # ID-like digit runs ("G482917", "39284") are bled from neighboring
        # number columns, not type/status answers.
        if v and len(re.sub(r"\D", "", v)) >= 3:
            return ""
        return v

    if field in {"license_issue_date", "license_expiration_date",
                 "dea_issue_date", "dea_expiration_date",
                 "board_expiration_date"}:
        return extract_date(text) or extract_comb_date(text)

    if field == "ssn":
        m = re.search(r"\b(\d{3})[\s\-]?(\d{2})[\s\-]?(\d{4})\b", text)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        # Comb/spaced digits: "9 2 1 - 6 4 - 8 6 1 3" -> 921-64-8613
        d = digits_only(text)
        if re.fullmatch(r"[\d\s\-]+", text) and len(d) == 9:
            return f"{d[:3]}-{d[3:5]}-{d[5:]}"
        return ""

    if field == "dob":
        return extract_date(text) or extract_comb_date(text)

    if field == "degree":
        return _clean_degree(text)

    if field == "gender":
        return _clean_gender(text)

    if field == "suffix":
        return _clean_suffix(text)

    if field == "country":
        return _clean_country(text)

    if field in {"street", "billing_address"}:
        return _clean_street(text)

    if field == "suite":
        s = _strip_edges(text).lstrip("#").strip()
        s = re.sub(r"^(?:suite|ste|apt|unit|bldg|building|floor|fl|room|rm)\s*[#.:]?\s*", "", s, flags=re.I)
        if not s or len(s) > 18:
            return ""
        if s.lower() in {"zip", "state", "city", "county", "phone", "fax", "street", "address", "code"}:
            return ""
        if _has_boilerplate(s) or _looks_like_caption(s):
            return ""
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/]{0,17}", s):
            return s
        # OCR can leave a short token with punctuation.
        m = re.search(r"[A-Za-z0-9][A-Za-z0-9\-/]{0,17}", s)
        return m.group(0) if m else ""

    if field in {"city", "county", "billing_city"}:
        return _clean_city_county(text)

    if field in {"state", "billing_state"}:
        return normalize_state(text)

    if field in {"zip", "billing_zip"}:
        return extract_zip(text)

    if field in {"phone", "fax", "billing_phone", "billing_fax", "back_office_phone"}:
        return extract_phone_labeled(text)

    if field in {"accepting_new_patients", "handicap_accessible",
                 "telemedicine", "teledentistry",
                 "parking_accessible", "entrance_accessible",
                 "restroom_accessible", "exam_room_accessible",
                 "elevator_accessible", "ramp_accessible"}:
        return _clean_yes_no(text)

    if field in {"email", "billing_email"}:
        return extract_email(text)

    if field == "website":
        s = _strip_edges(text)
        m = re.search(r"(?:https?://)?(?:www\.)?[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+(?:/\S*)?", s)
        if not m:
            return ""
        val = m.group(0).rstrip(".,;")
        return val if "." in val and len(val) <= 120 else ""

    if field == "hours":
        return _clean_hours(text)

    if field == "taxonomy":
        return _clean_taxonomy(text)

    if field in {"specialty", "primary_specialty", "secondary_specialty"}:
        return _clean_specialty(text)

    if field in {"practice_name", "group_corporate_name", "group_name_tax",
                 "board_name", "billing_company", "department_name",
                 "check_payable_to", "building_name", "arrangement_name",
                 "arrangement_type"}:
        s = _clean_plain_text(text, max_len=140, trust=trust)
        if not s:
            return ""
        low = s.lower()
        if low in {"name", "practice name", "group name", "clinic name", "business name",
                   "same as above", "same as practice name", "n/a", "na", "none"}:
            return ""
        if field in {"practice_name", "group_corporate_name"} and re.search(
                r"\b(?:email|phone|fax|tax id|npi|address|suite|city|state|zip"
                r"|must|exactly|irs)\b", low):
            return ""
        # A lone function word is instruction prose, never a business name
        # ("... Ownership Interest in Practice Name in ...").
        if field in {"practice_name", "group_corporate_name"} and low in {
                "in", "the", "of", "to", "a", "an", "and", "or", "for", "on",
                "at", "is", "it", "as", "by", "with", "from", "this", "that"}:
            return ""
        if field == "board_name" and re.search(
                r"\b(?:exam|exams|applicable|certification\s+of|code|codes|initial|"
                r"recertif\w*|certificate\s+no|expiration|dates?|month\s*/\s*year|"
                r"specialty\s+boards?|under\s+this|"
                r"mm\s*dd\s*yyyy|dd\s*mm\s*yyyy|mm\s*/\s*dd\s*/\s*yyyy)\b", low):
            return ""
        # Date-format placeholders are comb-header chrome, never a board.
        if field == "board_name" and re.search(r"\b(?:yyyy|mm/dd|dd/mm)\b", low):
            return ""
        return s

    if field == "street_number":
        return _clean_street_number(text)

    if field == "group_number":
        return _clean_short_code(text, max_len=24)

    if field in {"location_number", "site_number"}:
        return _clean_number(text)

    # Generic fallback for additional labels.
    return _clean_plain_text(text, max_len=160)


def _clean_yes_no(raw: str) -> str:
    """Normalise a Yes/No questionnaire answer.

    Printed option rows ("Yes No") and N/A responses are ambiguous/empty and
    return "" so blank forms stay clean; a single clear answer wins.  A
    checked-box mark on the option row (``X YES NO`` / ``YES X NO``) selects
    the marked option — the convention comes from the document.
    """
    s = _strip_edges(clean_value(raw, 60))
    if not s:
        return ""
    low = s.lower()
    if re.search(r"\bn\s*/\s*a\b|\bna\b|\bnot\s+applicable\b", low):
        return ""
    conv = _CB_CONV.get()
    marked = _marked_option(s, ("YES", "NO"), conv)
    if not marked:
        marked = _marked_option(s, ("YES", "NO"),
                                "before" if conv == "after" else "after")
    if marked:
        return marked.capitalize()
    yes = bool(re.search(r"\byes\b|\byes\.|\by\b", low))
    no = bool(re.search(r"\bno\b|\bnone\b|\bn\b", low))
    if yes and not no:
        return "Yes"
    if no and not yes:
        return "No"
    return ""


_MARK_OPTIONS_RE = re.compile(r"[\s,;•·]+")
_MARK_CHARS = {"X", "✓", "✔", "☒", "■", "◼", "●", "☑"}

# Option words used to vote on the checked-box convention of a document.
_CB_OPTION_WORDS = {"YES", "NO", "MALE", "FEMALE"}

# Per-extraction checked-box convention ("before" = the mark precedes its
# label, CAQH/KY style; "after" = the mark follows its label, NC style).
# Set once per document by :func:`extract_observations`; the default keeps
# standalone callers on the historical mark-before behaviour.
_CB_CONV: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "_cb_conv", default="before")


def _detect_checkbox_convention(doc: Document) -> str:
    """Detect where checked-box marks sit relative to option labels.

    Flattened forms render a checked box as an X/✓ glyph.  Some forms place
    the box BEFORE its label (``☒ YES ☐ NO`` -> ``X YES NO``), others AFTER
    (``YES ☒`` / ``NO ☐`` -> ``Male Female X``).  A mark sitting between two
    options (``YES X NO``) is ambiguous on its own; unambiguous marks
    elsewhere in the document vote for the convention.  Default: before.
    """
    before = after = 0
    for page in doc.pages:
        for line in page.lines:
            toks = [t.text.strip(".·•,") for t in sorted(line.tokens, key=lambda t: t.x0)]
            toks = [t for t in toks if t]
            for i, t in enumerate(toks):
                if t not in _MARK_CHARS:
                    continue
                prev_opt = any(toks[j].upper() in _CB_OPTION_WORDS
                               for j in range(max(0, i - 2), i))
                next_opt = any(toks[j].upper() in _CB_OPTION_WORDS
                               for j in range(i + 1, min(len(toks), i + 3)))
                if prev_opt and not next_opt:
                    after += 1
                elif next_opt and not prev_opt:
                    before += 1
    return "after" if after > before else "before"


def _marked_option(raw: str, options: tuple[str, ...], conv: str = "before") -> str:
    """Return the option selected by a checked-box mark (X/✓ glyph).

    Flattened forms render a checked box as an X/✓ glyph next to its option
    label.  ``conv="before"`` means the mark precedes the label
    (``GENDER* MALE X FEMALE`` -> Female, CAQH/KY style); ``conv="after"``
    means the mark follows the label (``Male Female X`` -> Female, NC style).
    The option set bounds the search so unrelated glyphs cannot select.
    """
    toks = [t for t in _MARK_OPTIONS_RE.split(raw.upper()) if t.strip(".·•")]

    def _opt_at(i: int) -> str:
        t2c = toks[i].strip(".·•,")
        for opt in options:
            if t2c == opt:
                return opt
        return ""

    if conv == "after":
        for i, t in enumerate(toks):
            tt = t.strip(".·•")
            if tt in _MARK_CHARS or tt == "X":
                # Option immediately before the mark (noise tokens skipped).
                for j in range(i - 1, max(-1, i - 4), -1):
                    o = _opt_at(j)
                    if o:
                        return o
        return ""
    for i, t in enumerate(toks):
        tt = t.strip(".·•")
        if tt in _MARK_CHARS or tt == "X":
            for j in range(i + 1, len(toks)):
                o = _opt_at(j)
                if o:
                    return o
    return ""


def _clean_gender(raw: str) -> str:
    """Accept only unambiguous Male/Female values from a Gender/Sex label."""
    s = _strip_edges(clean_value(raw, 60))
    if not s:
        return ""
    # Checked-box marker: "MALE X FEMALE" -> Female (mark-before convention)
    # or "Male Female X" -> Female (mark-after convention).  The document's
    # convention comes from its unambiguous rows; try the other one as a
    # fallback so a lone mixed-layout row still resolves.
    conv = _CB_CONV.get()
    marked = _marked_option(s, ("MALE", "FEMALE"), conv)
    if not marked:
        marked = _marked_option(s, ("MALE", "FEMALE"),
                                "before" if conv == "after" else "after")
    if marked:
        return marked.capitalize().title()
    low = s.lower()
    female = bool(re.search(r"\bfemale\b|\bf\b(?![a-z])", low))
    male = bool(re.search(r"\bmale\b|\bm\b(?![a-z])", low))
    if female and not male:
        return "Female"
    if male and not female:
        return "Male"
    if female and male:
        # Both options printed on the same row — ambiguous, skip.
        return ""
    if re.search(r"\bnon[\s\-]?binary\b", low):
        return "Other"
    return ""


def _clean_degree(raw: str) -> str:
    """Accept only plausible credential tokens (MD, DO, PhD, ...)."""
    from .normalize import is_credential, normalize_credential

    # Parenthesized spans are either an answer expansion ("MD (Doctor of
    # Medicine)" keeps MD) or a printed option list ("(MD, DO, DDS, ...)" —
    # the inner list is rejected below as 2+ credentials).
    s = clean_value(re.sub(r"\([^)]*\)", " ", str(raw)), 80)
    if not s:
        return ""
    creds: list[str] = []
    for tok in re.split(r"[\s,;/|]+", s):
        tok = tok.strip(".:")
        if not tok:
            continue
        # Avoid lower-case English words that collide with credential codes
        # (e.g. OCR boilerplate "do", "pa", "as").  Dotted forms (M.D.) and
        # upper-case tokens are accepted.
        if tok != tok.upper() and "." not in raw:
            continue
        if tok.upper() in {"MD", "DO", "DPM", "DC", "DDS", "DMD", "PHD", "PSYD",
                           "EDD", "DNP", "DSC", "MSW", "LCSW", "LMSW", "LICSW",
                           "MFT", "LMFT", "LPC", "LPCC", "MS", "MED", "MSC", "MPH",
                           "MBA", "MPA", "MHA", "RN", "BSN", "MSN", "APRN", "NP",
                           "FNP", "AGNP", "PMHNP", "CNS", "CRNA", "CNM", "PA",
                           "PAC", "OD", "AUD", "DVM", "PHARMD", "RPH", "JD"}:
            creds.append(normalize_credential(tok))
            if len(creds) >= 4:
                break
            continue
        raw_tok = tok if "." in tok else tok
        if is_credential(raw_tok) and (raw_tok == raw_tok.upper() or "." in raw_tok):
            creds.append(normalize_credential(raw_tok))
            if len(creds) >= 4:
                break
    # De-duplicate preserving order.
    uniq: list[str] = []
    for c in creds:
        if c and c.upper() not in [u.upper() for u in uniq]:
            uniq.append(c)
    # Instruction fragments around a credential are chrome, not answers:
    # "ISSUING DEGREE (DO NOT ABBREVIATE)" must not yield "DO".
    if re.search(r"\b(?:not|no|abbreviate|only|etc|please|other)\b", s, re.I):
        return ""
    # A printed option list ("MD, DO, DC, MSW" / "MD/DO/DC/PhD/MSW/...") is
    # form chrome, not an entered degree.  On flattened forms a dual degree
    # ("MD, PhD") is indistinguishable from a truncated option row, so 2+
    # credentials are treated as chrome.
    if len(uniq) >= 2:
        return ""
    return ", ".join(uniq)


def _clean_suffix(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 30)).upper().replace(".", "").strip()
    if s in {"JR", "SR", "II", "III", "IV", "V"}:
        return s.title() if s in {"JR", "SR"} else s
    m = re.search(r"\b(JR|SR|II|III|IV|V)\b", s)
    return m.group(1) if m else ""


def _clean_country(raw: str) -> str:
    s = _strip_edges(clean_value(raw, 50))
    if not s:
        return ""
    up = s.upper()
    if up in {"USA", "US", "U.S.A.", "U.S.", "UNITED STATES", "UNITED STATES OF AMERICA"}:
        return "USA"
    if re.fullmatch(r"[A-Za-z][A-Za-z.'\- ]{1,38}", s):
        return s
    return ""


def _clean_street_number(raw: str) -> str:
    s = clean_value(raw, 30)
    m = re.search(r"(?:^|\s)(\d{1,6}[A-Za-z]?)(?=\s|$)", s)
    return m.group(1) if m else ""


def _clean_contact_name(raw: str, trust: bool = False) -> str:
    s = _strip_edges(clean_value(raw, 100))
    if not s:
        return ""
    s = re.split(r"\s{2,}", s)[0]
    if re.search(r"\d|@|:", s):
        return ""
    if not trust and _has_boilerplate(s):
        return ""
    # Titles like "Dr." are fine; reject caption phrases.
    parts = [p.strip(" ,;") for p in s.split() if p.strip(" ,;")]
    if not parts or len(parts) > 5:
        return ""
    if not trust and _looks_like_caption(" ".join(parts)):
        return ""
    for p in parts:
        if not re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]*,?", p):
            return ""
        if not trust and p.strip(".,").lower() in _CAPTION_WORDS:
            return ""
    return " ".join(parts).strip(",")


# ---------------------------------------------------------------------------
# Label discovery and line segmentation
# ---------------------------------------------------------------------------

def _bbox_for_span(spans: list[tuple[int, int, Token]], start: int, end: int,
                   line: Line) -> tuple[float, float, float, float]:
    xs0: list[float] = []
    ys0: list[float] = []
    xs1: list[float] = []
    ys1: list[float] = []
    for s, e, tok in spans:
        if e <= start or s >= end:
            continue
        xs0.append(tok.x0)
        ys0.append(tok.y0)
        xs1.append(tok.x1)
        ys1.append(tok.y1)
    if not xs0:
        return line.x0, line.y0, line.x1, line.y1
    return min(xs0), min(ys0), max(xs1), max(ys1)


def find_labels(line: Line) -> tuple[str, list[tuple[int, int, Token]], list[_LabelHit]]:
    """Find non-overlapping canonical label matches on a visual line."""
    text, spans = line.layout()
    if not text:
        return text, spans, []
    candidates: list[tuple[int, int, int, int, str, str]] = []
    # index in FIELD_PATTERNS = priority
    for prio, (field, patterns) in enumerate(FIELD_PATTERNS.items()):
        rx = field_regex(field)
        for m in rx.finditer(text):
            s, e = m.start(), m.end()
            if e <= s:
                continue
            # Trim whitespace captured at edges so bboxes/segments are clean.
            matched = m.group(0)
            lead = len(matched) - len(matched.lstrip())
            trail = len(matched) - len(matched.rstrip())
            s += lead
            e -= trail
            if e <= s:
                continue
            candidates.append((s, -(e - s), prio, e, field, text[s:e]))
    candidates.sort()
    hits: list[_LabelHit] = []
    last_end = 0
    for s, _neg_len, _prio, e, field, mtxt in candidates:
        if s < last_end:
            continue
        x0, y0, x1, y1 = _bbox_for_span(spans, s, e, line)
        hits.append(_LabelHit(field=field, start=s, end=e, text=mtxt,
                              x0=x0, y0=y0, x1=x1, y1=y1))
        last_end = e
    return text, spans, hits


# ---------------------------------------------------------------------------
# Confidence helpers
# ---------------------------------------------------------------------------

def _source_base(source: str, conf: float, method: str) -> float:
    conf = max(0.0, min(100.0, float(conf)))
    if method == "widget_hint":
        return 0.96
    same = method == "same_line"
    if source == "widget":
        return 1.0 if same else 0.95
    if source == "text":
        return 0.94 if same else 0.82
    if source == "synthetic":
        return 0.93 if same else 0.84
    if source == "ocr":
        base = 0.82 if same else 0.70
        return base * max(0.25, conf / 100.0)
    if source == "ocr_ink":
        base = 0.62 if same else 0.50
        return base * max(0.2, conf / 100.0)
    return 0.6 if same else 0.5


def _clamp_conf(value: float) -> float:
    return round(max(0.12, min(0.99, value)), 3)


def _dominant_source(tokens: Iterable[Token]) -> str:
    toks = list(tokens)
    if not toks:
        return "text"
    if any(t.source == "widget" for t in toks):
        return "widget"
    # If OCR data is present, report the weakest/dominant OCR mode.
    sources = [t.source for t in toks]
    if "ocr_ink" in sources:
        return "ocr_ink"
    if "ocr" in sources:
        return "ocr"
    if "synthetic" in sources:
        return "synthetic"
    return "text"


# ---------------------------------------------------------------------------
# Geometry extraction (above / below caption rows)
# ---------------------------------------------------------------------------

def _tokens_for_column(tokens: list[Token], col_x0: float, col_x1: float) -> list[Token]:
    selected: list[Token] = []
    for tok in tokens:
        cx = (tok.x0 + tok.x1) / 2.0
        # A wide widget belongs to the column its left edge starts in, or where
        # its centre sits, or (for a full-width name box / left-aligned value
        # row) where it overlaps the column.
        if tok.x0 >= col_x0 - 6 and tok.x0 < col_x1:
            selected.append(tok)
        elif tok.x0 < col_x0 and tok.x1 > col_x0 + 2 and cx < col_x1:
            # Overlap-from-the-left: a row label ("Name") bleeding into this
            # column is not a value, but a real word is.
            if tok.text.strip(".,;:").lower() not in _CAPTION_WORDS:
                selected.append(tok)
        elif col_x0 <= cx < col_x1:
            selected.append(tok)
    return selected


def _assemble_column_value(tokens: list[Token], field: str = "") -> tuple[str, list[Token]]:
    if not tokens:
        return "", []
    widget_toks = [t for t in tokens if t.source == "widget"]
    if widget_toks:
        chosen = sorted(widget_toks, key=lambda t: t.x0)
        return " ".join(t.text for t in chosen), chosen

    # A lone initial/suffix token ("R" under a "(MI)" caption) is a value.
    if len(tokens) == 1 and field in {"middle_name", "suffix"} \
            and re.fullmatch(r"[A-Za-z]", tokens[0].text):
        return tokens[0].text, tokens

    # Prefer multi-character tokens; drop isolated comb letters if any
    # multi-character token exists.
    multi = [t for t in tokens if len(t.text) > 1]
    singles = [t for t in tokens if len(t.text) == 1]
    if multi:
        chosen = sorted(multi, key=lambda t: t.x0)
        return " ".join(t.text for t in chosen), chosen
    # All single characters: treat as comb letters/digits (e.g. CAQH comb rows
    # "E l l i s o n" or spaced SSNs "9 2 1 - 6 4 - 8 6 1 3").
    if len(singles) >= 2 and all(re.fullmatch(r"[A-Za-z0-9\-]", t.text) for t in singles):
        same_source = len({t.source for t in singles}) == 1
        if same_source:
            chosen = sorted(singles, key=lambda t: t.x0)
            return "".join(t.text for t in chosen), chosen
    return "", []


# Fields whose multi-hit rows are column captions, never values.  Rows with
# two or more of these hits are skipped when scanning above/below candidates
# so a "Last First MI" caption block cannot be read as a value of a nearby
# "City County State Zip" caption.
_CAPTION_ROW_FIELDS = {
    "last_name", "first_name", "middle_name", "suffix",
    "city", "county", "state", "zip", "degree",
}

_INLINE_ADDRESS_RE = re.compile(
    r"^([A-Za-z][A-Za-z .'\-]{1,40}),?\s+([A-Z]{2})\.?\s+(\d{5})(?:\s*\(([A-Za-z][A-Za-z .\-]{1,30})\))?\s*$"
)


def _caption_rows(doc: Document) -> set[tuple[int, int]]:
    """(page, line_number) keys of rows carrying 2+ column-caption hits."""
    out: set[tuple[int, int]] = set()
    for page in doc.pages:
        for line in page.lines:
            _text, _spans, hits = find_labels(line)
            n = sum(1 for h in hits if h.field in _CAPTION_ROW_FIELDS)
            if n >= 2:
                out.add((page.number, line.number))
    return out


# Checkbox / affirmative marks that must never be pulled into a column value
# by the wide-value tail recovery in _column_candidates.
_RECOVERY_CHROME = {"yes", "no", "x", "na", "n/a", "none", "true", "false",
                    "checked", "unchecked", "select", "initial"}


def _column_candidates(hit: _LabelHit, lines: list[Line], col_x0: float, col_x1: float,
                       above: bool, window: float = 60.0,
                       next_x0: Optional[float] = None,
                       caption_rows: Optional[set] = None,
                       table_state_row: bool = False,
                       paren_line_block: bool = False) -> list[tuple[float, str, list[Token]]]:
    """Find positioned tokens in the same column directly above/below a label.

    Token-level vertical tests (rather than whole-line y0/y1) matter because
    noisy OCR lines can merge two visual rows; a widget token sitting cleanly
    15pt above a caption is still valid even if an instruction word on its
    visual line extends below it.

    ``next_x0`` is the x-start of the following caption on the same row (if
    any).  Tokens physically closer to the next caption column are dropped so
    adjacent columns ("Last | First | MI" with values "Ellison Maya Renee")
    cannot bleed into each other.
    """
    found: list[tuple[float, str, list[Token]]] = []
    seen: set[str] = set()
    edge = hit.y0 if above else hit.y1
    for other in lines:
        # Caption rows (2+ column captions) are not value sources.
        if caption_rows and (other.page, other.number) in caption_rows:
            continue
        if table_state_row:
            # Multi-state license table rows start with the state code
            # ("NC  Ne  2019-047382  03/14/2027") — those are other-state
            # licenses, never the primary license_number value.
            first_tok = min(other.tokens, key=lambda t: t.x0) if other.tokens else None
            if first_tok is not None and re.fullmatch(r"[A-Za-z]{2}", first_tok.text) \
                    and first_tok.text.upper() in US_STATES:
                continue
        if paren_line_block and ("(" in other.text or ")" in other.text):
            # Degree values never carry parentheses; a parenthesized candidate
            # row is an instruction/option example ("Type of Program
            # (Psychology, Public Health, MBA, etc.)") whose isolated tokens
            # must not become degree values.
            continue
        eligible: list[Token] = []
        for tok in other.tokens:
            if above:
                if tok.cy < edge - 1.0 and tok.y1 >= edge - window:
                    eligible.append(tok)
            else:
                # A token qualifies when its centre is below the caption box
                # OR its whole row starts below the caption's top (scanned
                # forms overlap: the OCR caption box extends over the typed
                # value row, e.g. "Last Name:" bottom at 267 vs "Patel" at
                # 263-270 — the cy test alone would drop the real value).
                if ((tok.cy > edge + 1.0 or other.y0 >= hit.y0 + 3.0)
                        and tok.y0 <= edge + window):
                    eligible.append(tok)
        if not eligible:
            continue
        col_tokens = _tokens_for_column(eligible, col_x0, col_x1)
        if next_x0 is not None and col_tokens:
            # Drop words that sit closer to the NEXT caption column (bleed).
            # Comb letters (single characters) are exempt: a comb value such as
            # "1 2 0 0" spans toward the next caption but belongs to this one.
            ref = hit.x0
            kept = [t for t in col_tokens
                    if len(t.text) == 1
                    or abs(t.x0 - ref) <= abs(next_x0 - t.x0)]
            # A wide value's tail is dropped above only because it sits right of
            # this label's LEFT edge and so measures closer to the next caption
            # ("Hill Country Orthopedic Associates," | "PA" before the next
            # column).  Recover tokens that are contiguous with the kept run's
            # right end — they belong to this value, not the next column.
            if kept:
                kept_ids = {id(t) for t in kept}
                dropped = [t for t in col_tokens if id(t) not in kept_ids]
                right_x1 = max(t.x1 for t in kept)
                for t in sorted(dropped, key=lambda t: t.x0):
                    # never pull a checkbox / affirmative mark into the value
                    if t.text.strip(" .").lower() in _RECOVERY_CHROME:
                        continue
                    if right_x1 <= t.x0 <= right_x1 + 20.0:
                        kept.append(t)
                        right_x1 = t.x1
            col_tokens = kept
        # Recover a token orphaned just left of the column when it is
        # contiguous with the selected run: value rows sometimes sit left of
        # their (City) header, so "Overland" ends a few points before "Park"
        # and would otherwise be dropped ("Park" alone).
        if col_tokens:
            first_x0 = min(t.x0 for t in col_tokens)
            keep = {id(t) for t in col_tokens}
            for t in eligible:
                if id(t) not in keep and t.x1 <= first_x0 \
                        and first_x0 - t.x1 <= 8.0 \
                        and t.x0 >= col_x0 - 40.0:
                    col_tokens.append(t)
                    keep.add(id(t))
            col_tokens.sort(key=lambda t: t.x0)
        # Mixed-source row: on scanned-and-typed forms the typed value
        # (native text) shares the visual row with OCR'd printed question
        # text ("Patel Is there any other name under which ...").  The
        # native tokens are the entered value; the OCR words are chrome.
        srcs = {t.source for t in col_tokens}
        if "text" in srcs and (srcs & {"ocr", "ocr_ink"}):
            nat = [t for t in col_tokens if t.source in ("text", "widget")]
            if nat:
                col_tokens = nat
        if not col_tokens:
            continue
        raw_val, chosen = _assemble_column_value(col_tokens, hit.field)
        if not chosen or not raw_val.strip():
            continue
        key = raw_val.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        if above:
            gap = max(0.0, edge - max(t.y1 for t in chosen))
        else:
            gap = max(0.0, min(t.y0 for t in chosen) - edge)
        found.append((gap, raw_val, chosen))
    found.sort(key=lambda item: item[0])
    return found[:4]


def _make_observation(field: str, raw: str, page: int, method: str,
                      label_text: str, source: str, bbox: tuple[float, float, float, float],
                      confidence: float, line_index: int, hint: str = "",
                      trust: bool = False) -> Observation | None:
    value = normalize_field_value(field, raw, label_text, trust=trust)
    if not value:
        return None
    x0, y0, x1, y1 = bbox
    return Observation(
        field=field, value=value, raw=raw.strip()[:260], page=page,
        confidence=_clamp_conf(confidence), method=method,
        label_text=label_text[:120], source=source,
        x0=x0, y0=y0, x1=x1, y1=y1, line_index=line_index, hint=hint,
    )


# ---------------------------------------------------------------------------
# Widget hint extraction
# ---------------------------------------------------------------------------

# Exact-match hints for bare captions that the FIELD_PATTERNS regexes cannot
# match on their own (e.g. "MI", "NPI", "Last", "Address", "Degrees").
_BARE_HINT_FIELDS: dict[str, str] = {
    "last": "last_name", "last name": "last_name", "surname": "last_name",
    "first": "first_name", "first name": "first_name",
    "middle": "middle_name", "middle name": "middle_name",
    "mi": "middle_name", "middle initial": "middle_name",
    "suffix": "suffix",
    "degree": "degree", "degrees": "degree", "degree s": "degree",
    "npi": "individual_npi",
    "tax id": "tax_id", "tax id number": "tax_id",
    "gender": "gender", "sex": "gender",
    "dob": "dob", "birth date": "dob", "date of birth": "dob",
    "ssn": "ssn", "social security number": "ssn",
    "street": "street", "address": "street",
    "city": "city", "state": "state", "zip": "zip", "zip code": "zip",
    "county": "county",
    "phone": "phone", "telephone": "phone", "phone number": "phone",
    "fax": "fax", "fax number": "fax",
    "email": "email", "e mail": "email", "email address": "email",
    "office manager": "office_manager", "office administrator": "office_manager",
    "name": "person_name",
}

_HINT_PLACEHOLDER_RE = re.compile(
    r"(?:text\s*field|text|check\s*box|checkbox|radio|button|combo\s*box|"
    r"entry|field|chkbox|chk\s*box|page|form)\b[\s_\-]*\d*[a-z]?",
    re.I,
)


def _normalize_hint(hint: str) -> str:
    """Canonicalise an AcroForm field name for label matching.

    Handles ``p4_Last``, ``topmostSubform[0].Page1[0].TextField_3``,
    ``LastName1a``, ``City_2``, ``MI1a`` and OCR-ish fragments.
    """
    h = clean_value(hint, 120)
    if not h:
        return ""
    h = re.sub(r"(?i)^topmostsubform\s*\[\s*\d*\s*\]\s*\.", "", h)
    h = re.sub(r"(?i)^page\s*\d*\s*\[\s*\d*\s*\]\s*\.?", "", h)
    h = re.sub(r"^p\d+[_\.]", "", h)
    h = h.replace("_", " ")
    # Split CamelCase ("LastName" -> "Last Name", "GroupBusiness" -> "Group Business").
    h = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", h)
    h = re.sub(r"\s+", " ", h).strip()
    # Strip trailing index suffixes: "City 2", "MI1a", "Name 199", "III.0".
    h = re.sub(r"[.\s]*\d+[a-z]?[.\s]*$", "", h)
    h = re.sub(r"\s+", " ", h).strip()
    # OCR-ish fragments seen in real AcroForm names.
    h = re.sub(r"(?i)\bmed\s*caid\b", "Medicaid", h)
    h = re.sub(r"(?i)\bmed\s*care\b", "Medicare", h)
    h = re.sub(r"(?i)\bprov\s*der\b", "Provider", h)
    h = re.sub(r"(?i)\bnpid\b", "NPI", h)
    return h.strip()


def _field_for_hint(hint: str) -> str:
    h = _normalize_hint(hint)
    if not h:
        return ""
    low = h.lower()
    if low in _BARE_HINT_FIELDS:
        return _BARE_HINT_FIELDS[low]
    if _HINT_PLACEHOLDER_RE.fullmatch(h) or re.fullmatch(r"\d+[a-z]?", h):
        return ""
    best: tuple[int, int, int, str] | None = None
    for prio, field in enumerate(FIELD_PATTERNS):
        if field in {"other_name"}:
            continue
        rx = field_regex(field)
        m = rx.search(h)
        if not m:
            continue
        # Prefer longer matched labels, then earlier start, then specific fields.
        cand = (-(m.end() - m.start()), m.start(), prio, field)
        if best is None or (cand[0], cand[1], cand[2]) < (best[0], best[1], best[2]):
            best = cand
    if best:
        return best[3]
    # Bare first token ("MI 1a", "Last 2", "Degrees") when nothing else matched.
    toks = low.split()
    if toks and toks[0] in _BARE_HINT_FIELDS:
        return _BARE_HINT_FIELDS[toks[0]]
    return ""


def _checkbox_hint_keys(doc: Document) -> set[tuple[int, str]]:
    """(page, name) keys of checkbox/radio/button widgets — never trusted as hints."""
    out: set[tuple[int, str]] = set()
    for cb in (doc.metadata.get("checkboxes") or [] if doc.metadata else []):
        t = (cb.get("type") or "").lower()
        if "check" in t or "radio" in t or "button" in t or "sign" in t:
            try:
                page_no = int(cb.get("page") or 0)
            except Exception:
                page_no = 0
            out.add((page_no, (cb.get("name") or "").strip().lower()))
    return out


def _hint_observations(doc: Document, trust_hints: str = "person") -> list[Observation]:
    # trust_hints:
    #   "none"   -> ignore widget-name hints entirely.
    #   "person" -> only unambiguous person-name hints (CAQH-style AcroForm
    #               names are frequently shifted fragments; other fields are
    #               read from the printed labels).
    #   "all"    -> trust every hint that maps to a known field.
    if trust_hints == "none":
        return []
    trusted_all = trust_hints == "all"
    trusted_hint_fields = {
        "last_name", "first_name", "middle_name",
        "other_last_name", "other_first_name", "other_middle_name",
    }
    cb_keys = _checkbox_hint_keys(doc)
    out: list[Observation] = []
    for page in doc.pages:
        for li, line in enumerate(page.lines):
            for tok in line.tokens:
                hint = getattr(tok, "hint", "") or ""
                if not hint or tok.source != "widget":
                    continue
                if (page.number, hint.strip().lower()) in cb_keys:
                    continue
                field = _field_for_hint(hint)
                if not field:
                    continue
                if not trusted_all and field not in trusted_hint_fields:
                    continue
                obs = _make_observation(
                    field, tok.text, page.number, "widget_hint",
                    hint, "widget", (tok.x0, tok.y0, tok.x1, tok.y1),
                    0.96, li, hint=hint, trust=True,
                )
                if obs:
                    out.append(obs)
    return out


# ---------------------------------------------------------------------------
# Main extraction entry point
# ---------------------------------------------------------------------------

# Fields whose value may be typed into a box to the LEFT of the caption on
# scanned forms (value-before-caption layout).
_ID_VALUE_FIELDS = {"license_number", "dea_number", "ssn", "caqh_id",
                    "individual_npi", "group_npi", "medicare_id", "medicaid_id",
                    "upin", "tax_id"}


def extract_observations(doc: Document, trust_hints: str = "person") -> list[Observation]:
    """Extract all valid label-anchored observations from a Document.

    ``trust_hints`` controls how much AcroForm field-name hints are trusted:
    "none" | "person" (default) | "all".
    """
    observations: list[Observation] = []
    boundary_rx = boundary_regex()
    cap_rows = _caption_rows(doc)
    # Per-document checked-box convention (mark before/after its option
    # label) so Yes/No and Gender rows with X glyphs resolve correctly.
    _CB_CONV.set(_detect_checkbox_convention(doc))

    for page in doc.pages:
        lines = page.lines
        for li, line in enumerate(lines):
            text, spans, hits = find_labels(line)
            if not hits:
                continue
            if _INLINE_ADDRESS_RE.match(text.strip()):
                # The inline parser owns this line ("Oklahoma City, OK 73102");
                # caption hits on it are place-name fragments ("City" inside
                # "Oklahoma City") and must not anchor observations.
                continue
            for hi, hit in enumerate(hits):
                next_start = hits[hi + 1].start if hi + 1 < len(hits) else len(text)
                field = hit.field
                label_text = hit.text

                # ---------------- same line, right of label ----------------
                seg_end = max(hit.end, next_start)
                raw = text[hit.end:seg_end] if seg_end > hit.end else ""
                # Trim a leading separator that the label regex did not eat.
                raw = raw.lstrip(" \t:;,-–—#*=|")
                # A filled widget's value is also rendered as appearance-stream
                # text on the same visual line; collapse an exact "X X" doubling
                # back to "X" (two different adjacent widgets are untouched).
                _words = raw.split()
                if len(_words) >= 4 and len(_words) % 2 == 0:
                    _h = len(_words) // 2
                    if _words[:_h] == _words[_h:]:
                        raw = " ".join(_words[:_h])
                if raw.strip():
                    # Find contributing tokens for source/bbox.
                    span_end = next_start if next_start < len(text) else len(text)
                    contributors: list[Token] = []
                    for s, e, tok in spans:
                        if e <= hit.end or s >= span_end:
                            continue
                        contributors.append(tok)
                    if contributors:
                        src = _dominant_source(contributors)
                        avg_conf = sum(t.conf for t in contributors) / len(contributors)
                        bbox = (min(t.x0 for t in contributors), min(t.y0 for t in contributors),
                                max(t.x1 for t in contributors), max(t.y1 for t in contributors))
                    else:
                        src, avg_conf = "text", 100.0
                        bbox = (hit.x0, hit.y0, hit.x1, hit.y1)
                    # For OCR tokens, avoid grabbing native single letters.
                    conf = _source_base(src, avg_conf, "same_line")
                    # Small penalty if the text came from an isolated single char.
                    if len(raw.strip()) == 1 and not raw.strip().isdigit():
                        conf -= 0.12
                    obs = _make_observation(field, raw, page.number, "same_line",
                                            label_text, src, bbox, conf, li)
                    if obs is None and contributors and field in {"phone", "fax",
                                                                  "billing_phone",
                                                                  "billing_fax"}:
                        # The sliced raw string can be polluted by interleaved
                        # OCR noise ("(217) "B55- 555-0142").  Retry with only
                        # the native-text tokens of the same span: typed values
                        # are clean and the noise tokens drop out.
                        nat = sorted((t for t in contributors if t.source == "text"),
                                     key=lambda t: t.x0)
                        if nat:
                            alt = " ".join(t.text for t in nat)
                            if alt.strip() and alt.strip() != raw.strip():
                                obs = _make_observation(
                                    field, alt, page.number, "same_line",
                                    label_text, "text",
                                    (min(t.x0 for t in nat), min(t.y0 for t in nat),
                                     max(t.x1 for t in nat), max(t.y1 for t in nat)),
                                    _source_base("text", 100.0, "same_line"), li)
                    if obs:
                        observations.append(obs)

                # Value-before-caption layout: scanned forms type the ID into
                # a box to the LEFT of its caption ("18472  Mississippi State
                # Medical License Number:").  Only for ID fields, and only
                # when a native, ID-shaped leading token precedes every
                # caption hit on the row with no other ID caption in between.
                if field in _ID_VALUE_FIELDS and line.tokens:
                    first_hit_x0 = min(h.x0 for h in hits)
                    leading = min(line.tokens, key=lambda t: t.x0)
                    id_between = any(h2.field in _ID_VALUE_FIELDS
                                     and h2.x0 >= leading.x1 - 2 and h2.x0 < hit.x0
                                     for h2 in hits)
                    if (not id_between and leading.source == "text"
                            and leading.x1 <= first_hit_x0 + 2
                            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-/]{2,19}",
                                             leading.text)
                            and re.search(r"\d", leading.text)
                            and not re.fullmatch(r"\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}",
                                                 leading.text)):
                        obs = _make_observation(field, leading.text, page.number,
                                                "same_line", label_text, "text",
                                                (leading.x0, leading.y0, leading.x1,
                                                 leading.y1),
                                                _source_base("text", 100.0, "same_line"),
                                                li)
                        if obs:
                            observations.append(obs)

                # ---------------- above / below caption values ----------------
                # Column runs from the label's left edge to the next label on
                # the same caption row (or page margin).
                col_x0 = hit.x0 - 12.0
                if hi + 1 < len(hits):
                    col_x1 = hits[hi + 1].x0 - 3.0
                else:
                    col_x1 = page.width - 24.0
                if col_x1 <= col_x0 + 8.0:
                    col_x1 = min(page.width - 12.0, col_x0 + 180.0)

                next_x0 = hits[hi + 1].x0 if hi + 1 < len(hits) else None
                # A license caption sharing its header row with a state column
                # anchors a multi-state license table, not the home license.
                table_state = (field == "license_number"
                               and any(h.field in ("state", "license_state") for h in hits))
                for above in (True, False):
                    method = "above" if above else "below"
                    neighbors = _column_candidates(hit, lines, col_x0, col_x1, above=above,
                                                  next_x0=next_x0, caption_rows=cap_rows,
                                                  table_state_row=table_state,
                                                  paren_line_block=(field == "degree"))
                    for rank, (gap, raw_val, chosen) in enumerate(neighbors):
                        src = _dominant_source(chosen)
                        avg_conf = sum(t.conf for t in chosen) / len(chosen)
                        bbox = (min(t.x0 for t in chosen), min(t.y0 for t in chosen),
                                max(t.x1 for t in chosen), max(t.y1 for t in chosen))
                        conf = _source_base(src, avg_conf, method)
                        conf -= 0.055 * rank
                        if gap > 30:
                            conf -= 0.05
                        obs = _make_observation(field, raw_val, page.number, method,
                                                label_text, src, bbox, conf, li)
                        if obs:
                            observations.append(obs)
                        # The NEAREST valid candidate is the caption's value;
                        # farther rows belong to a neighbouring field/section
                        # (CAQH comb rows shift one row and would otherwise
                        # duplicate values across captions).  Skip rejected
                        # candidates and try at most 3 rows.
                        if obs is not None or src == "widget" or rank >= 2:
                            break

    # ---------------- inline "City, ST ZIP (County)" address rows ----------
    # Flattened forms sometimes type the city/state/zip run left-aligned in
    # one string instead of under each caption (IL Appendix A Section K).
    for page in doc.pages:
        for li, line in enumerate(page.lines):
            if not line.tokens:
                continue
            joined = " ".join(t.text for t in sorted(line.tokens, key=lambda t: t.x0))
            m = _INLINE_ADDRESS_RE.match(joined.strip())
            if not m or m.group(2) not in US_STATES:
                continue
            src = _dominant_source(line.tokens)
            conf = _source_base(src, 100.0 if src != "text" else 92.0, "same_line")
            bbox = (min(t.x0 for t in line.tokens), line.y0,
                    max(t.x1 for t in line.tokens), line.y1)
            for field, val in (("city", m.group(1)), ("state", m.group(2)),
                               ("zip", m.group(3)), ("county", m.group(4) or "")):
                if not val:
                    continue
                # A 3+ word "city" is a city+county run glued together
                # ("Overland Park Johnson KS 66211") — the caption columns
                # split those correctly.  Skip the city, keep state/zip.
                if field == "city" and len(val.split()) >= 3:
                    continue
                obs = _make_observation(field, val, page.number, "same_line",
                                        "inline address", src, bbox, conf, li)
                if obs:
                    observations.append(obs)

    # ---------------- ordered name-row fallback ----------------
    # When a caption row carries 2+ name-column captions ("(Last) (First)
    # (MI)") and the value row below is left-aligned (NJ MC-5 types
    # "Ellison Maya R" starting at the row margin), assign the leading
    # name-like tokens to the captions in order.  Only fires for name fields
    # that produced no observation anywhere in the document.
    existing_fields = {o.field for o in observations}
    missing_names = [f for f in ("last_name", "first_name", "middle_name", "suffix")
                     if f not in existing_fields]
    # A 2+ word last_name observation is usually a left-aligned name RUN
    # captured whole by a column caption ("Ellison Maya" from "Last First
    # MI").  Remember its first token so the ordered-row parse below can
    # confirm the run and emit the structured surname.
    weak_last_tok = ""
    for o in observations:
        if o.field == "last_name" and len(o.value.split()) >= 2:
            weak_last_tok = o.value.split()[0]
            break
    if missing_names or weak_last_tok:
        _ROW_SKIP = {w.lower() for w in ("last", "first", "middle", "mi", "name",
                                         "suffix", "jr", "sr", "ii", "iii", "iv",
                                         "etc", "maiden", "none", "n/a", "na")}
        _ROW_SKIP |= _NAME_STOPWORDS
        for page in doc.pages:
            for li, line in enumerate(page.lines):
                _text, _spans, hits = find_labels(line)
                col_hits = sorted((h for h in hits if h.field in
                                   ("last_name", "first_name", "middle_name", "suffix")),
                                  key=lambda h: h.x0)
                # Two captions normally anchor the ordered parse; a single
                # caption is enough when confirming a captured name run
                # (weak_last_tok), e.g. IL headers "Last  First  MI".
                if len(col_hits) < 2 and not weak_last_tok:
                    continue
                # Nearest value row just above OR below the caption row.
                value_line = None
                best_dy = 25
                for other in page.lines:
                    dy = other.y0 - line.y0
                    if 0 < abs(dy) < best_dy and abs(dy) < 25:
                        value_line = other
                        best_dy = abs(dy)
                if value_line is None:
                    continue
                # If the row carries a "Label:" prefix (e.g. "1. Name of
                # Applicant: Ellison Maya Renee None"), only the text after
                # the last colon is the value.  Rows without a colon must not
                # be instruction prose.
                toks_sorted = sorted(value_line.tokens, key=lambda t: t.x0)
                colon_x1 = -1.0
                for tok in toks_sorted:
                    if tok.text.rstrip().endswith(":"):
                        colon_x1 = tok.x1
                if colon_x1 < 0 and _has_boilerplate(value_line.text):
                    continue
                vals: list[Token] = []
                for tok in toks_sorted:
                    if colon_x1 >= 0 and tok.x0 < colon_x1:
                        continue
                    if not re.fullmatch(r"[A-Za-z][A-Za-z.'’\-]*\.?", tok.text) or len(tok.text) > 20:
                        continue
                    # Names are capitalised; lowercase prose words are not.
                    if not tok.text[0].isupper():
                        continue
                    if tok.text.strip(".,:").lower() in _ROW_SKIP:
                        continue
                    vals.append(tok)
                if len(vals) < len(col_hits):
                    continue
                for hit, tok in zip(col_hits, vals):
                    allow = hit.field in missing_names
                    if (not allow and hit.field == "last_name" and weak_last_tok
                            and tok.text.strip(".,:") == weak_last_tok):
                        # The run's Last-column token confirms the multiword
                        # observation is a captured name run; emit the
                        # structured surname — its "below" method outranks
                        # the run-slice "above" observation.
                        allow = True
                    if not allow:
                        continue
                    obs = _make_observation(hit.field, tok.text, page.number, "below",
                                            hit.text, _dominant_source([tok]),
                                            (tok.x0, tok.y0, tok.x1, tok.y1), 0.82, li)
                    if obs:
                        observations.append(obs)
                        if hit.field in missing_names:
                            missing_names.remove(hit.field)
                        if hit.field == "last_name":
                            weak_last_tok = False
                if not missing_names and not weak_last_tok:
                    break
            if not missing_names and not weak_last_tok:
                break

    # AcroForm field-name hints (dedupe exact duplicates later for efficiency).
    hint_obs = _hint_observations(doc, trust_hints)
    observations.extend(hint_obs)

    # Remove exact duplicates (same field/value/page/method/line) keeping the
    # highest confidence one.
    best: dict[tuple, Observation] = {}
    for obs in observations:
        key = (obs.field, obs.value.lower(), obs.page, obs.method, obs.line_index)
        prev = best.get(key)
        if prev is None or obs.confidence > prev.confidence:
            best[key] = obs
    result = list(best.values())
    result.sort(key=lambda o: (o.page, o.y0, o.x0, o.field, -o.confidence))
    return result


__all__ = ["Observation", "extract_observations", "normalize_field_value", "find_labels"]
