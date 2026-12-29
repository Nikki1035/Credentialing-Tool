"""Tax ID filtering and location resolution for provider data.

The resolver consumes a *precomputed* extraction (from
:func:`extractor.profiles.extract_form`) so the document is never extracted
twice.  It:

  1. Normalises every observed / queried Tax ID to ``XX-XXXXXXX``.
  2. Assigns each location exactly one Tax ID — its own if the form provides
     one, otherwise the single global provider Tax ID when there is only one.
     Locations are never duplicated under every Tax ID.
  3. Filters strictly by the queried Tax ID (``available_tax_ids``,
     ``query_matched``); a mismatch blanks the provider and returns no
     locations (``status="no_match"``).
  4. Builds a provider summary from the extraction fields.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional

from .models import Document
from .fields import Observation
from .normalize import normalize_tax_id
from .profiles import extract_form


# ---------------------------------------------------------------------------
# Tax ID collection
# ---------------------------------------------------------------------------

_GLOBAL_TAX_FIELDS = ("tax_id", "primary_tax_id", "individual_tax_id", "group_tax_id")


def _collect_tax_ids(fields: Dict[str, Any], locations: List[Dict[str, Any]]) -> "OrderedDict[str, None]":
    """Ordered, de-duplicated, normalised Tax IDs found in the document."""
    found: "OrderedDict[str, None]" = OrderedDict()
    for f in _GLOBAL_TAX_FIELDS:
        v = normalize_tax_id(fields.get(f, ""))
        if v:
            found[v] = None
    for loc in locations:
        v = normalize_tax_id(loc.get("tax_id", ""))
        if v:
            found[v] = None
    return found


def _global_tax_id(fields: Dict[str, Any]) -> str:
    """The provider-level Tax ID (if any), normalised."""
    for f in _GLOBAL_TAX_FIELDS:
        v = normalize_tax_id(fields.get(f, ""))
        if v:
            return v
    return ""


# ---------------------------------------------------------------------------
# Location normalisation
# ---------------------------------------------------------------------------

_LOCATION_KEYS = [
    "street", "suite", "city", "state", "zip", "county", "phone", "fax",
    "email", "hours", "group_npi", "practice_name", "office_manager",
    "billing_contact", "back_office_phone", "site_specific_medicaid",
    "group_name_tax", "group_number",
    # questionnaire / billing details — emitted only when present
    "accepting_new_patients", "handicap_accessible", "telemedicine",
    "billing_address", "billing_city", "billing_state", "billing_zip",
    "billing_phone", "billing_fax", "billing_email",
]


def _normalise_location(loc: Dict[str, Any], index: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "id": f"loc_{index}_{loc.get('role', 'additional')}",
        "role": loc.get("role", "additional"),
    }
    if loc.get("location_number") is not None:
        out["location_number"] = loc["location_number"]
    # Optional per-location fields are included only when a value was found
    # ("if present, otherwise ignore") — blanks are omitted, not fabricated.
    for k in _LOCATION_KEYS:
        v = loc.get(k)
        if v not in (None, ""):
            out[k] = v
    if not out.get("zip") and (loc.get("zip_code")):
        out["zip"] = loc["zip_code"]
    group_npis = loc.get("group_npis") or ([loc["group_npi"]] if loc.get("group_npi") else [])
    if group_npis:
        out["group_npis"] = [g for g in group_npis if g]
    if loc.get("individual_npi"):
        out["individual_npi"] = loc["individual_npi"]
    out["tax_id"] = normalize_tax_id(loc.get("tax_id", ""))
    out["pages"] = loc.get("pages", []) or []
    out["confidence"] = loc.get("confidence", 0.8)
    out["low_confidence"] = bool(loc.get("low_confidence", False))
    if loc.get("notes"):
        out["notes"] = loc["notes"]
    return out


# ---------------------------------------------------------------------------
# Provider summary
# ---------------------------------------------------------------------------

def _build_provider_summary(fields: Dict[str, Any]) -> Dict[str, Any]:
    first = fields.get("first_name", "") or ""
    last = fields.get("last_name", "") or ""
    name = fields.get("provider_name") or fields.get("full_name") or " ".join(p for p in (first, last) if p)
    specialties: List[str] = []
    for sf in ("primary_specialty", "secondary_specialty", "specialty", "taxonomy"):
        v = fields.get(sf)
        if v and v not in specialties:
            specialties.append(v)
    # Named specialties (primary / secondary / generic) drive the count and the
    # labelled listing; a bare taxonomy code is not counted as a specialty.
    primary = fields.get("primary_specialty") or ""
    secondary = fields.get("secondary_specialty") or ""
    named: List[str] = []
    for v in (primary, secondary, fields.get("specialty") or ""):
        if v and v not in named:
            named.append(v)
    labelled: List[str] = []
    if primary:
        labelled.append(f"Primary: {primary}")
    if secondary:
        labelled.append(f"Secondary: {secondary}")
    if not labelled:
        labelled = list(named)
    return {
        "name": name,
        "npi": fields.get("individual_npi") or fields.get("group_npi") or "",
        "caqh_id": fields.get("caqh_id", "") or "",
        "ssn": fields.get("ssn", "") or "",
        "individual_npi": fields.get("individual_npi", "") or "",
        "group_npi": fields.get("group_npi", "") or "",
        "specialties": specialties,
        "specialty_count": len(named),
        "primary_specialty": primary,
        "secondary_specialty": secondary,
        "specialties_display": "; ".join(labelled),
        "board": {
            "name": fields.get("board_name") or None,
            "expiration": fields.get("board_expiration_date") or None,
        },
    }


def _empty_provider() -> Dict[str, Any]:
    return {
        "name": "",
        "npi": "",
        "caqh_id": "",
        "ssn": "",
        "individual_npi": "",
        "group_npi": "",
        "specialties": [],
        "specialty_count": 0,
        "primary_specialty": "",
        "secondary_specialty": "",
        "specialties_display": "",
        "board": {"name": None, "expiration": None},
    }


# ---------------------------------------------------------------------------
# Main resolver
# ---------------------------------------------------------------------------

def resolve_provider(
    doc: Document,
    tax_id_query: Optional[str] = None,
    form_type: Optional[str] = None,
    extraction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve provider data, grouping/filtering locations by Tax ID.

    Args:
        doc: The document (used only when ``extraction`` is not supplied).
        tax_id_query: Optional Tax ID to filter by.
        form_type: Optional form type (used only when ``extraction`` is absent).
        extraction: Precomputed :func:`extract_form` payload.  When omitted it
            is computed here (one extraction per document).

    Returns a dict with ``status``, ``form_type``, ``kind``, ``fields``,
    ``provider``, ``locations``, ``tax_id_query``, ``tax_ids_found``,
    ``query_matched``, ``available_tax_ids``, ``low_confidence_notes`` and
    ``notes``.
    """
    if extraction is None:
        extraction = extract_form(doc, form_type=form_type)

    kind = extraction.get("kind", "provider")
    form_type_out = extraction.get("form_type", form_type or "generic")

    # Reference documents carry no provider data.
    if kind == "reference":
        return {
            "status": "reference",
            "form_type": form_type_out,
            "kind": "reference",
            "fields": {},
            "provider": _empty_provider(),
            "locations": [],
            "tax_id_query": tax_id_query,
            "tax_ids_found": [],
            "query_matched": False,
            "available_tax_ids": [],
            "low_confidence_notes": [],
            "notes": extraction.get("notes", []) or ["Reference document — no provider data extracted."],
            "reference": extraction.get("reference", {}),
        }

    raw_fields: Dict[str, Any] = dict(extraction.get("fields") or {})
    raw_locations: List[Dict[str, Any]] = extraction.get("locations") or []

    tax_id_query = tax_id_query.strip() if isinstance(tax_id_query, str) else tax_id_query
    tax_ids_found = list(_collect_tax_ids(raw_fields, raw_locations).keys())
    norm_query = normalize_tax_id(tax_id_query) if tax_id_query else ""
    query_matched = bool(norm_query) and norm_query in tax_ids_found

    # --- Tax ID query mismatch -> no_match, blank provider, no locations ---
    if tax_id_query and not query_matched:
        return {
            "status": "no_match",
            "form_type": form_type_out,
            "kind": kind,
            "fields": {},
            "provider": _empty_provider(),
            "locations": [],
            "tax_id_query": tax_id_query,
            "tax_ids_found": tax_ids_found,
            "query_matched": False,
            "available_tax_ids": [],
            "low_confidence_notes": [],
            "notes": [f"Tax ID {tax_id_query} not found in document."],
        }

    # --- Assign a single global Tax ID to locations that have none ---
    global_tax = _global_tax_id(raw_fields)
    assign_tax = ""
    if len(tax_ids_found) == 1:
        assign_tax = tax_ids_found[0]
    elif global_tax:
        assign_tax = global_tax

    locations: List[Dict[str, Any]] = []
    for i, loc in enumerate(raw_locations):
        nl = _normalise_location(loc, i)
        if not nl["tax_id"] and assign_tax:
            nl["tax_id"] = assign_tax
        locations.append(nl)

    # --- Filter by queried Tax ID (only when it matched) ---
    note_parts: List[str] = []
    if tax_id_query and query_matched:
        available_tax_ids = [norm_query]
        kept = [loc for loc in locations if loc["tax_id"] == norm_query]
        for loc in locations:
            if loc["tax_id"] != norm_query:
                note_parts.append(
                    f"Location {loc.get('street') or loc.get('city') or loc['id']} "
                    f"excluded (tax ID {loc['tax_id'] or 'unspecified'} ≠ queried {norm_query})"
                )
        locations = kept
        raw_fields["tax_id"] = norm_query
    else:
        available_tax_ids = tax_ids_found

    # --- Provider summary ---
    provider = _build_provider_summary(raw_fields)

    # --- Group / office NPI rollup (NPI-2): the global group NPI plus every
    # per-location group NPI, de-duplicated in discovery order. ---
    group_npis: List[str] = []
    if not (tax_id_query and query_matched) and provider.get("group_npi"):
        group_npis.append(provider["group_npi"])
    for loc in locations:
        for g in (loc.get("group_npis")
                  or ([loc["group_npi"]] if loc.get("group_npi") else [])):
            if g and g not in group_npis:
                group_npis.append(g)
    if group_npis:
        provider["group_npis"] = group_npis

    # --- Low-confidence notes ---
    lcn: List[str] = []
    for obs in (extraction.get("observations") or []):
        if isinstance(obs, Observation) and obs.low_confidence:
            lcn.append(f"{obs.field} = {obs.value} (low confidence: {obs.method})")
    lcn.extend(extraction.get("notes", []) or [])

    return {
        "status": "success",
        "form_type": form_type_out,
        "kind": kind,
        "fields": raw_fields,
        "provider": provider,
        "locations": locations,
        "tax_id_query": tax_id_query,
        "tax_ids_found": tax_ids_found,
        "query_matched": query_matched,
        "available_tax_ids": available_tax_ids,
        "low_confidence_notes": lcn,
        "notes": note_parts,
    }