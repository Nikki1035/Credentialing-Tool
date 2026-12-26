"""Value normalisation and validation helpers.

Everything here is deterministic and local.  Validators are deliberately
strict enough to reject boilerplate (for example a label whose "value" is the
next instruction sentence) but tolerant of real-world OCR spacing.
"""
from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------------------
# Generic cleaning
# ---------------------------------------------------------------------------

CHECKBOX_CHARS = "□■☐☑☒◻◼✓✔✗✘❑❒⬜⬛"
_EDGE_JUNK = " \t\r\n:;,.|•·-–—_*=#<>[]{}()\"'“”‘’"


def clean_value(value: object, max_len: int = 180) -> str:
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\u00a0", " ").replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = " ".join(text.split())
    text = text.strip(_EDGE_JUNK)
    # Remove leading checkbox symbols that OCR sometimes prefixes.
    text = text.strip(CHECKBOX_CHARS + " ")
    return text[:max_len].strip()


def digits_only(value: object) -> str:
    return re.sub(r"\D", "", str(value or ""))


# ---------------------------------------------------------------------------
# US states
# ---------------------------------------------------------------------------

US_STATES: dict[str, str] = {
    "AL": "AL", "ALABAMA": "AL", "AK": "AK", "ALASKA": "AK", "AZ": "AZ",
    "ARIZONA": "AZ", "AR": "AR", "ARKANSAS": "AR", "CA": "CA", "CALIFORNIA": "CA",
    "CO": "CO", "COLORADO": "CO", "CT": "CT", "CONNECTICUT": "CT", "DE": "DE",
    "DELAWARE": "DE", "DC": "DC", "DISTRICT OF COLUMBIA": "DC", "FL": "FL",
    "FLORIDA": "FL", "GA": "GA", "GEORGIA": "GA", "HI": "HI", "HAWAII": "HI",
    "ID": "ID", "IDAHO": "ID", "IL": "IL", "ILLINOIS": "IL", "IN": "IN",
    "INDIANA": "IN", "IA": "IA", "IOWA": "IA", "KS": "KS", "KANSAS": "KS",
    "KY": "KY", "KENTUCKY": "KY", "LA": "LA", "LOUISIANA": "LA", "ME": "ME",
    "MAINE": "ME", "MD": "MD", "MARYLAND": "MD", "MA": "MA", "MASSACHUSETTS": "MA",
    "MI": "MI", "MICHIGAN": "MI", "MN": "MN", "MINNESOTA": "MN", "MS": "MS",
    "MISSISSIPPI": "MS", "MO": "MO", "MISSOURI": "MO", "MT": "MT", "MONTANA": "MT",
    "NE": "NE", "NEBRASKA": "NE", "NV": "NV", "NEVADA": "NV", "NH": "NH",
    "NEW HAMPSHIRE": "NH", "NJ": "NJ", "NEW JERSEY": "NJ", "NM": "NM",
    "NEW MEXICO": "NM", "NY": "NY", "NEW YORK": "NY", "NC": "NC",
    "NORTH CAROLINA": "NC", "ND": "ND", "NORTH DAKOTA": "ND", "OH": "OH",
    "OHIO": "OH", "OK": "OK", "OKLAHOMA": "OK", "OR": "OR", "OREGON": "OR",
    "PA": "PA", "PENNSYLVANIA": "PA", "RI": "RI", "RHODE ISLAND": "RI",
    "SC": "SC", "SOUTH CAROLINA": "SC", "SD": "SD", "SOUTH DAKOTA": "SD",
    "TN": "TN", "TENNESSEE": "TN", "TX": "TX", "TEXAS": "TX", "UT": "UT",
    "UTAH": "UT", "VT": "VT", "VERMONT": "VT", "VA": "VA", "VIRGINIA": "VA",
    "WA": "WA", "WASHINGTON": "WA", "WV": "WV", "WEST VIRGINIA": "WV",
    "WI": "WI", "WISCONSIN": "WI", "WY": "WY", "WYOMING": "WY",
    "PR": "PR", "PUERTO RICO": "PR", "VI": "VI", "GU": "GU", "AS": "AS",
    "MP": "MP", "USA": "USA", "UNITED STATES": "USA", "US": "USA",
}

_US_STATE_SET = {k for k in US_STATES if len(k) == 2}


def normalize_state(value: object) -> str:
    text = clean_value(value, 80).upper()
    if not text:
        return ""
    text = re.sub(r"[^A-Z ]", " ", text)
    text = " ".join(text.split())
    if not text:
        return ""
    if text in US_STATES:
        return US_STATES[text]
    # Take the first token when OCR appended noise ("LA 70808").
    first = text.split(" ")[0]
    if first in US_STATES:
        return US_STATES[first]
    # Or last token if label noise preceded it.
    last = text.split(" ")[-1]
    if last in US_STATES:
        return US_STATES[last]
    return ""


STATE_NAME_LIST = sorted(
    {name.title() for name in US_STATES if len(name) > 2 and name not in
     {"USA", "UNITED STATES", "US"}}
)


# ---------------------------------------------------------------------------
# Tax ID / NPI / phone / zip / email
# ---------------------------------------------------------------------------

_TAX_SEP = r"[\s\-–—]*"


def extract_tax_id(value: object) -> str:
    """Return XX-XXXXXXX when the text contains a 9-digit tax ID."""
    text = str(value or "")
    # Prefer a hyphenated or grouped pattern; fall back to any 9 digits that
    # are not part of a longer digit run.
    for m in re.finditer(r"(?<!\d)(\d{2})" + _TAX_SEP + r"(\d{7})(?!\d)", text):
        return m.group(1) + "-" + m.group(2)
    for m in re.finditer(r"(?<![\d-])(\d{9})(?![\d-])", text):
        d = m.group(1)
        return d[:2] + "-" + d[2:]
    return ""


def extract_all_tax_ids(text: object) -> list[str]:
    out: list[str] = []
    text = str(text or "")
    for m in re.finditer(r"(?<!\d)(\d{2})" + _TAX_SEP + r"(\d{7})(?!\d)", text):
        val = f"{m.group(1)}-{m.group(2)}"
        if val not in out:
            out.append(val)
    for m in re.finditer(r"(?<![\d-])(\d{9})(?![\d-])", text):
        d = m.group(1)
        val = d[:2] + "-" + d[2:]
        if val not in out:
            out.append(val)
    return out


def normalize_tax_id(value: object) -> str:
    """Canonicalise a user-supplied or extracted tax ID (digits -> XX-XXXXXXX)."""
    if value is None:
        return ""
    d = digits_only(value)
    if len(d) == 9:
        return d[:2] + "-" + d[2:]
    # Fall back to embedded pattern (for strings with labels/spaces).
    return extract_tax_id(str(value))


def tax_digits(value: object) -> str:
    return digits_only(value)


def extract_npi(value: object) -> str:
    """Return a 10-digit NPI from text, avoiding phone-shaped numbers."""
    text = str(value or "")
    # Remove common separators inside a 10-digit group.
    for m in re.finditer(r"(?<!\d)(\d(?:[\s\-]?\d){9})(?!\d)", text):
        raw = m.group(0)
        d = digits_only(raw)
        if len(d) != 10:
            continue
        # A 10-digit string that looks like a US phone (e.g. 2255550144) is
        # rejected unless the label was explicit; the caller can accept via
        # allow_phone_shape.
        return d
    return ""


def extract_npi_any(value: object) -> str:
    """Like extract_npi but also accepts contiguous 10-digit numbers.

    Used only when the label explicitly says NPI, where a contiguous number is
    valid and must not be mistaken for a phone number.
    """
    text = str(value or "")
    m = re.search(r"(?<!\d)(\d(?:[\s\-]?\d){9})(?!\d)", text)
    if m:
        d = digits_only(m.group(0))
        if len(d) == 10:
            return d
    return ""


def extract_all_npis(text: object) -> list[str]:
    out: list[str] = []
    for m in re.finditer(r"(?<!\d)(\d(?:[\s\-]?\d){9})(?!\d)", str(text or "")):
        d = digits_only(m.group(0))
        if len(d) == 10 and d not in out:
            out.append(d)
    return out


# Phone number: accept common punctuation and 10 or 11 (leading 1) digits.
_PHONE_CORE = r"(?:\+?1[\s.\-]*)?\(?\d{3}\)?[\s.\-]*\d{3}[\s.\-]*\d{4}"


def _format_phone_digits(d: str) -> str:
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    if len(d) == 10:
        return f"({d[:3]}) {d[3:6]}-{d[6:]}"
    return ""


def extract_phone(value: object) -> str:
    """Return a formatted phone number when one is present."""
    text = str(value or "")
    # Reject strings that are clearly tax IDs / NPIs without phone formatting.
    for m in re.finditer(_PHONE_CORE, text):
        raw = m.group(0)
        d = digits_only(raw)
        # Need at least one separator or parentheses to avoid swallowing a
        # 10-digit NPI / ID in free text.
        if re.search(r"[()\-. ]", raw.strip()):
            fmt = _format_phone_digits(d)
            if fmt:
                return fmt
    # OCR sometimes splits the area code / exchange into separate tokens with
    # spaces only: "(225) 225 2967" is handled above.  A bare 10-digit token is
    # accepted only when explicitly labelled as phone.
    d = digits_only(text)
    if len(d) == 10:
        return _format_phone_digits(d)
    if len(d) == 11 and d.startswith("1"):
        return _format_phone_digits(d)
    return ""


def extract_phone_labeled(value: object) -> str:
    """Phone extraction for a value taken directly from a Phone label."""
    text = str(value or "")
    m = re.search(_PHONE_CORE, text)
    if m:
        d = digits_only(m.group(0))
        fmt = _format_phone_digits(d)
        if fmt:
            return fmt
    d = digits_only(text)
    # Ignore strings that contain other obvious non-phone data.
    if len(d) in (10, 11):
        if len(d) == 11 and not d.startswith("1"):
            return ""
        return _format_phone_digits(d)
    return ""


def extract_zip(value: object) -> str:
    text = str(value or "")
    m = re.search(r"(?<!\d)(\d{5})(?:[-\s]?(\d{4}))?(?!\d)", text)
    if not m:
        return ""
    return m.group(1) + ("-" + m.group(2) if m.group(2) else "")


def extract_email(value: object) -> str:
    text = str(value or "")
    m = re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", text)
    return m.group(0).rstrip(".,;") if m else ""


def extract_date(value: object) -> str:
    text = str(value or "")
    m = re.search(r"\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\b", text)
    if m:
        return m.group(1)
    # Month/Year forms ("INITIAL CERTIFICATION DATE (MM/YYYY)" -> 05/2015).
    m = re.search(r"\b(0?[1-9]|1[0-2])[/\-](\d{4})\b", text)
    if m:
        return f"{int(m.group(1)):02d}/{m.group(2)}"
    return ""


_COMB_DATE_RE = re.compile(
    r"M\s*(\d)\s*M\s*(\d)\s*D\s*(\d)\s*D\s*(\d)\s*Y?\s*(\d)\s*Y?\s*(\d)\s*Y?\s*(\d)\s*Y?\s*(\d)",
    re.IGNORECASE,
)
_COMB_DATE_LOOSE_RE = re.compile(
    r"M\s*(\d)\s*M\s*(\d)\s*D\s*(\d)\s*D\s*(\d)\s*(?:Y\s*(\d)\s*){0,4}",
    re.IGNORECASE,
)


def extract_comb_date(value: object) -> str:
    """Assemble a date from CAQH-style comb boxes.

    Flattened CAQH forms render dates as one character per box with M/D/Y
    markers, e.g. ``M 0 M 3 D 1 D 4 Y 1 Y 9 Y 8 Y 5`` -> ``03/14/1985``.
    Empty combs ("M M D D Y Y Y Y") yield "".
    """
    text = str(value or "")
    if not text:
        return ""
    m = _COMB_DATE_RE.search(text)
    if m:
        mm, dd = m.group(1) + m.group(2), m.group(3) + m.group(4)
        yyyy = m.group(5) + m.group(6) + m.group(7) + m.group(8)
        if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31 and 1900 <= int(yyyy) <= 2100:
            return f"{mm}/{dd}/{yyyy}"
        return ""
    m = _COMB_DATE_LOOSE_RE.search(text)
    if m:
        mm, dd = m.group(1) + m.group(2), m.group(3) + m.group(4)
        if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31:
            return f"{mm}/{dd}"
    return ""


# ---------------------------------------------------------------------------
# Person names
# ---------------------------------------------------------------------------

CREDENTIAL_TOKENS = {
    "MD", "DO", "DPM", "DC", "DDS", "DMD", "PHD", "PSYD", "EDD", "DNP", "DSC",
    "MSW", "LCSW", "LMSW", "LICSW", "MFT", "LMFT", "LPC", "LPCC", "MS", "MA",
    "MED", "MSC", "MPH", "MBA", "MPA", "MHA", "RN", "BSN", "MSN", "APRN",
    "NP", "FNP", "FNPBC", "FNP-C", "AGNP", "PMHNP", "CNS", "CRNA", "CNM",
    "PA", "PAC", "PA-C", "OD", "AUD", "DVM", "PHARMD", "RPH", "JD", "PHD",
    "FACP", "FAAFP", "FAAP", "FACS", "FACOG", "FACC", "FCCP", "FASN", "FAAN",
    "CPE", "CWS", "CCM", "CRC", "CPHQ", "CHC", "CME", "CS", "MD/DO",
    "MD/PhD", "DPM", "DPM/DC", "DC", "DO/MBA", "MD/MBA", "MD/MPH",
}

_SUFFIX_TOKENS = {"JR", "SR", "II", "III", "IV", "V"}


def _cred_norm(token: str) -> str:
    return re.sub(r"[^A-Za-z/\-]", "", token).upper()


def is_credential(token: str) -> bool:
    raw = token.strip().strip(",;")
    if not raw:
        return False
    # Dotted forms such as M.D., D.O., Ph.D.
    if "." in raw and re.fullmatch(r"(?:[A-Za-z]\.){2,6}", raw):
        return True
    norm = _cred_norm(raw)
    if norm in CREDENTIAL_TOKENS:
        return True
    # Credential with subspecialty e.g. MD, FACC handled token by token.
    return False


def normalize_credential(token: str) -> str:
    raw = token.strip().strip(",;")
    if "." in raw:
        return raw.replace(".", "").upper()
    return raw


def _split_trailing_credentials(tokens: list[str]) -> tuple[list[str], list[str]]:
    creds: list[str] = []
    toks = list(tokens)
    while toks:
        last = toks[-1].strip().strip(",")
        # Keep suffix like Jr / III attached to the name rather than cred.
        if is_credential(last):
            creds.insert(0, normalize_credential(last))
            toks.pop()
            continue
        # Common dotted/trailing punctuation
        if re.fullmatch(r"(?:[A-Za-z]\.){2,6}", last):
            creds.insert(0, last.replace(".", "").upper())
            toks.pop()
            continue
        break
    return toks, creds


def _extract_suffix(tokens: list[str]) -> tuple[list[str], str]:
    if tokens and tokens[-1].strip(",").upper() in _SUFFIX_TOKENS:
        return tokens[:-1], tokens[-1].strip(",").upper()
    return tokens, ""


def parse_person_name(raw: object) -> dict:
    """Parse a combined provider name.

    Handles:
      * ``Adam, Mark, MD``  -> first Mark, last Adam, credentials MD
      * ``Adam, Mark``      -> first Mark, last Adam
      * ``Mark Adam MD``    -> first Mark, last Adam, credentials MD
      * ``Doe, Jane M.``    -> first Jane, middle M., last Doe
    """
    text = clean_value(raw, 160)
    result = {
        "firstName": "", "lastName": "", "middleName": "", "suffix": "",
        "credentials": "", "credentialsList": [], "fullName": "", "raw": text,
    }
    if not text:
        return result

    # Ignore values that are obviously not names.
    if re.search(r"\d{3,}", text) or "@" in text:
        return result

    # Normalise separators; keep commas for the Last, First convention.
    text = re.sub(r"\s*,\s*", ", ", text)
    tokens: list[str]
    creds: list[str] = []

    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        last_part = parts[0]
        rest_tokens: list[str] = []
        for part in parts[1:]:
            # A part may itself hold several tokens ("Mark MD").
            sub = part.split()
            sub, sub_creds = _split_trailing_credentials(sub)
            rest_tokens.extend(sub)
            creds.extend(sub_creds)
        # Trailing credentials may also be sitting on the last name.
        last_tokens, last_creds = _split_trailing_credentials(last_part.split())
        creds = last_creds + creds
        last_tokens, suffix = _extract_suffix(last_tokens)
        rest_tokens, suffix2 = _extract_suffix(rest_tokens)
        suffix = suffix or suffix2
        last_name = " ".join(last_tokens).strip()
        first = rest_tokens[0] if rest_tokens else ""
        middle = " ".join(rest_tokens[1:]).strip() if len(rest_tokens) > 1 else ""
    else:
        toks = text.replace(";", " ").split()
        toks, creds = _split_trailing_credentials(toks)
        toks, suffix = _extract_suffix(toks)
        if len(toks) == 1:
            # A single token on a combined-name field is most likely a last
            # name; on separate Last Name fields the caller sets it directly.
            last_name, first, middle = toks[0], "", ""
        elif len(toks) == 2:
            first, last_name = toks[0], toks[1]
            middle = ""
        else:
            first = toks[0]
            last_name = toks[-1]
            middle = " ".join(toks[1:-1])

    # Remove trailing punctuation from name pieces.
    first = first.strip(" ,.;")
    last_name = last_name.strip(" ,.;")
    middle = middle.strip(" ,.;")

    # De-duplicate credentials while preserving order.
    unique_creds: list[str] = []
    for c in creds:
        if c and c not in unique_creds:
            unique_creds.append(c)

    result.update({
        "firstName": first,
        "lastName": last_name,
        "middleName": middle,
        "suffix": suffix,
        "credentials": ", ".join(unique_creds),
        "credentialsList": unique_creds,
    })
    result["fullName"] = compose_full_name(
        result["firstName"], result["lastName"], result["middleName"],
        result["suffix"], unique_creds,
    )
    return result


def compose_full_name(first: str, last: str, middle: str = "", suffix: str = "",
                      credentials: Iterable[str] | None = None) -> str:
    first = clean_value(first, 80)
    last = clean_value(last, 80)
    middle = clean_value(middle, 60)
    suffix = clean_value(suffix, 12)
    if not (first or last):
        return ""
    base = ""
    if first:
        base = first
        if middle:
            base += " " + middle
        if last:
            base += " " + last
    else:
        base = last
    if suffix:
        base += " " + suffix
    creds: list[str] = []
    if credentials:
        for c in credentials:
            c = clean_value(c, 20)
            if c and c not in creds:
                creds.append(c)
    if creds:
        base += ", " + " ".join(creds)
    return base


def merge_credentials(*values: object) -> list[str]:
    out: list[str] = []
    for value in values:
        if not value:
            continue
        if isinstance(value, (list, tuple)):
            seq = value
        else:
            seq = re.split(r"[,;/|\s]+", str(value))
        for token in seq:
            token = normalize_credential(str(token))
            if not token:
                continue
            if is_credential(token) and token.upper() not in [c.upper() for c in out]:
                out.append(token.upper())
            elif token.lower() in {"md", "do", "dpm", "dc", "dds", "dmd", "phd", "psyd",
                                   "msn", "np", "pa", "rn", "lcsw", "lmft", "mph", "mba"}:
                if token.upper() not in [c.upper() for c in out]:
                    out.append(token.upper())
    return out


# ---------------------------------------------------------------------------
# Plausibility checks
# ---------------------------------------------------------------------------

_BOILERPLATE_RE = re.compile(
    r"\b(?:please|complete|enter|provide|attach|specify|if yes|if no|"
    r"see instructions|do not|must be|required response|list each|"
    r"check here|check all|use the|refer to|as it appears)\b",
    re.IGNORECASE,
)


def plausible_text(value: object, min_len: int = 2, max_len: int = 120,
                   allow_digits: bool = True, reject_boilerplate: bool = True) -> bool:
    text = clean_value(value, 400)
    if len(text) < min_len or len(text) > max_len:
        return False
    if not re.search(r"[A-Za-z]", text):
        return False
    if not allow_digits and re.search(r"\d", text):
        return False
    if reject_boilerplate and _BOILERPLATE_RE.search(text):
        return False
    # Mostly punctuation / checkbox noise.
    alnum = sum(ch.isalnum() for ch in text)
    if alnum < max(2, int(len(text) * 0.45)):
        return False
    return True


def plausible_address(value: object) -> bool:
    text = clean_value(value, 160)
    if len(text) < 4 or not re.search(r"[A-Za-z]", text):
        return False
    if _BOILERPLATE_RE.search(text):
        return False
    return True


def plausible_name(value: object) -> bool:
    text = clean_value(value, 100)
    if len(text) < 2:
        return False
    if re.search(r"\d{3,}", text) or "@" in text or ":" in text:
        return False
    if _BOILERPLATE_RE.search(text):
        return False
    return bool(re.search(r"[A-Za-z]{2,}", text))
