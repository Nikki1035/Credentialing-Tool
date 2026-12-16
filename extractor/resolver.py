"""Tax ID filtering and location/resolution logic for provider data profiles.

Given extracted observations and a queried Tax ID, this module:
  1. Groups locations/roles under each Tax ID found in the document.
  2. Filters strictly by the queried Tax ID (output availableTaxIds,
     queryMatched, no other-tax locations).
  3. Deduplicates and selects the best observations per field.
  4. Computes confidence, source pages, evidence, and low-confidence notes.
  5. Produces a provider summary with names, NPIs, IDs, specialties, board.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

from .models import Document, PageData, Line, Token
from .fields import Observation, extract_observations
from .profiles import detect_form_type


# ---------------------------------------------------------------------------
# Tax ID extraction from observations and checkboxes
# ---------------------------------------------------------------------------

def _extract_tax_ids_from_observations(observations: list[Observation]) -> dict[str, str]:
    """Extract all observed Tax ID values keyed by their label field."""
    tax_ids: dict[str, str] = {}
    for obs in observations:
        field = obs.field
        mapping = {
            "tax_id": "tax_id",
            "primary_tax_id": "tax_id",
            "individual_tax_id": "individual_tax_id",
            "group_tax_id": "group_tax_id",
        }
        canonical = mapping.get(field)
        if canonical and obs.value:
            if canonical not in tax_ids:
                tax_ids[canonical] = obs.value
    return tax_ids


def _extract_tax_ids_from_checkboxes(doc) -> dict[str, str]:
    """Extract Tax ID from checkbox metadata (CAQH forms use checkboxes for tax ID selection)."""
    tax_ids: dict[str, str] = {}
    checkboxes = doc.metadata.get("checkboxes", []) if doc.metadata else []
    for cb in checkboxes:
        name = cb.get("name", "").lower()
        if cb.get("checked") and any(kw in name for kw in ["primary tax", "individual tax", "group tax", "tax id"]):
            # The checkbox name indicates which tax ID type is selected
            # The actual tax ID number might be in a nearby text field
            # For now, we'll mark that a tax ID selection was made
            # The actual value extraction would need to look at nearby fields
            if "primary" in name:
                tax_ids["primary_tax_id_selected"] = True
            elif "individual" in name:
                tax_ids["individual_tax_id_selected"] = True
            elif "group" in name:
                tax_ids["group_tax_id_selected"] = True
    return tax_ids


# ---------------------------------------------------------------------------
# Location record
# ---------------------------------------------------------------------------

class LocationRecord:
    """Represents a single practice location tied to a Tax ID."""

    def __init__(
        self,
        location_id: str,
        role: str,
        street: str = "",
        suite: str = "",
        city: str = "",
        state: str = "",
        zip_code: str = "",
        county: str = "",
        phone: str = "",
        fax: str = "",
        email: str = "",
        hours: str = "",
        group_npis: list[str] | None = None,
        individual_npi: str = "",
        tax_id: str = "",
        tax_id_role: str = "",
        pages: list[int] | None = None,
        evidence: list[tuple[str, float]] | None = None,
        confidence: float = 1.0,
        low_confidence: bool = False,
        notes: list[str] | None = None,
    ):
        self.location_id = location_id
        self.role = role
        self.street = street
        self.suite = suite
        self.city = city
        self.state = state
        self.zip_code = zip_code
        self.county = county
        self.phone = phone
        self.fax = fax
        self.email = email
        self.hours = hours
        self.group_npis = group_npis or []
        self.individual_npi = individual_npi
        self.tax_id = tax_id
        self.tax_id_role = tax_id_role
        self.pages = pages or []
        self.evidence = evidence or []  # list of (field, confidence)
        self.confidence = confidence
        self.low_confidence = low_confidence
        self.notes = notes or []

    def to_dict(self) -> dict:
        return {
            "id": self.location_id,
            "role": self.role,
            "street": self.street,
            "suite": self.suite,
            "city": self.city,
            "state": self.state,
            "zip": self.zip_code,
            "county": self.county,
            "phone": self.phone,
            "fax": self.fax,
            "email": self.email,
            "hours": self.hours,
            "group_npis": self.group_npis,
            "individual_npi": self.individual_npi,
            "tax_id": self.tax_id,
            "tax_id_role": self.tax_id_role,
            "pages": self.pages,
            "evidence": [{"field": e, "confidence": c} for e, c in self.evidence],
            "confidence": round(self.confidence, 3),
            "low_confidence": self.low_confidence,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Role inference from observations
# ---------------------------------------------------------------------------

def _infer_role(field: str, value: str, observations: list[Observation]) -> str:
    """ infer the role of a field value (primary, secondary, covering, etc.). """
    # Look at label context for role cues
    for obs in observations:
        if obs.page != 0 and obs.label_text:
            lbl = obs.label_text.lower()
            if "primary" in lbl and "practice" in lbl:
                return "primary"
            if "secondary" in lbl:
                return "secondary"
            if "covering" in lbl:
                return "covering"
            if "additional" in lbl:
                return "additional"
    # Default based on field name
    if "primary" in field.lower():
        return "primary"
    if "secondary" in field.lower():
        return "secondary"
    if "covering" in field.lower():
        return "covering"
    return "additional"


# ---------------------------------------------------------------------------
# Main resolver
# ---------------------------------------------------------------------------

def resolve_provider(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve provider data from a Document, filtering by Tax ID if requested.

    Args:
        doc: The document to resolve.
        tax_id_query: Optional Tax ID to filter by. If provided, only locations/
            roles belonging to this Tax ID are included.

    Returns:
        A dict with the following structure:
        {
            "status": "success" | "no_match",
            "form_type": str,
            "provider": {
                "name": str,
                "npi": str,
                "caqh_id": str,
                "ssn": str,
                "individual_npi": str,
                "group_npi": str,
                "specialties": [str],
                "board": {
                    "name": str | None,
                    "expiration": str | None,
                },
            },
            "tax_id_query": str | None,
            "tax_ids_found": list[str],  # all tax IDs observed in doc
            "query_matched": bool,  # does tax_id_query match any observed tax ID?
            "available_tax_ids": list[str],  # tax IDs after filtering
            "locations": [  # all locations grouped by tax ID
                {
                    "id": str,
                    "role": str,
                    "street": str,
                    "suite": str,
                    "city": str,
                    "state": str,
                    "zip": str,
                    "county": str,
                    "phone": str,
                    "fax": str,
                    "email": str,
                    "hours": str,
                    "group_npis": [str],
                    "individual_npi": str,
                    "tax_id": str,
                    "tax_id_role": str,
                    "pages": [int],
                    "evidence": [{"field": str, "confidence": float}],
                    "confidence": float,
                    "low_confidence": bool,
                    "notes": [str],
                }
            ],
            "low_confidence_notes": [str],
            "notes": [str],
        }
    """
    # Extract all observations
    observations = extract_observations(doc)
    form_type = detect_form_type(doc) if tax_id_query is None else None

    # Group observations by field
    by_field: dict[str, list[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    # Extract tax IDs observed in the document (from observations)
    observed_tax_ids = _extract_tax_ids_from_observations(observations)
    # Also extract from checkboxes (e.g., CAQH forms)
    checkbox_tax_info = _extract_tax_ids_from_checkboxes(doc)
    
    tax_ids_found = list(set(observed_tax_ids.values()))
    query_matched = tax_id_query in tax_ids_found if tax_id_query else False

    # Build location records grouped by tax ID
    # Each location gets a tax_id_role (primary, secondary, covering, additional)
    locations_by_tax_id: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Collect all location-relevant observations
    # We'll build location records from the observed fields

    # First, identify all unique tax IDs and their associated locations
    for tax_id_value in tax_ids_found:
        # Collect observations associated with this tax ID
        # Heuristic: observations on same page(s) with nearby geometry
        tx_obs: list[Observation] = []
        for obs in observations:
            if obs.field in ("tax_id", "primary_tax_id") and obs.value == tax_id_value:
                tx_obs.append(obs)

        # Also collect related fields that belong to this tax ID
        # by looking at same_page or nearby observations
        for field in ["street", "suite", "city", "state", "zip", "county",
                      "phone", "fax", "email", "hours",
                      "group_npi", "individual_npi",
                      "practice_name", "group_corporate_name",
                      "location_number", "site_number"]:
            for obs in by_field.get(field, []):
                # Simple heuristic: if tax_id is nearby (same page), include
                if obs.page in {o.page for o in tx_obs} or obs.page in [o.page for o in observations if o.field == "tax_id" and o.value == tax_id_value]:
                    pass  # we'll collect below

        # Build a location record for this tax ID
        # We need to gather all the location fields associated with this tax ID

        # Gather location fields
        street = ""
        suite = ""
        city = ""
        state = ""
        zip_code = ""
        county = ""
        phone = ""
        fax = ""
        email = ""
        hours = ""
        group_npis: list[str] = []
        individual_npi = ""
        practice_name = ""
        group_corporate_name = ""
        location_number = ""
        site_number = ""
        role = "additional"  # default

        # Collect values from observations, preferring same_line/widget_hint
        for obs in observations:
            # Skip if this observation is for a different tax ID
            if obs.field in ("tax_id", "primary_tax_id") and obs.value != tax_id_value:
                # Still include if it's the only tax ID in the form
                continue

            f = obs.field
            val = obs.value

            # Map observations to location fields
            if f == "street" and not street:
                street = val
            elif f == "suite" and not suite:
                suite = val
            elif f == "city" and not city:
                city = val
            elif f == "state" and not state:
                state = val
            elif f == "zip" and not zip_code:
                zip_code = val
            elif f == "county" and not county:
                county = val
            elif f == "phone" and not phone:
                phone = val
            elif f == "fax" and not fax:
                fax = val
            elif f == "email" and not email:
                email = val
            elif f == "hours" and not hours:
                hours = val
            elif f == "group_npi" and val not in group_npis:
                group_npis.append(val)
            elif f == "individual_npi" and not individual_npi:
                individual_npi = val
            elif f == "practice_name" and not practice_name:
                practice_name = val
            elif f == "group_corporate_name" and not group_corporate_name:
                group_corporate_name = val
            elif f == "location_number":
                location_number = val
            elif f == "site_number":
                site_number = val

        # Infer role
        role = _infer_role(location_number or "", location_number or "", observations)

        # Build location record
        loc_id = f"loc_{tax_id_value}_{role}_{len(locations_by_tax_id[tax_id_value])}"
        loc = LocationRecord(
            location_id=loc_id,
            role=role,
            street=street,
            suite=suite,
            city=city,
            state=state,
            zip_code=zip_code,
            county=county,
            phone=phone,
            fax=fax,
            email=email,
            hours=hours,
            group_npis=group_npis,
            individual_npi=individual_npi,
            tax_id=tax_id_value,
            tax_id_role=role,
            pages=list(set(obs.page for obs in observations if obs.field in ("street", "city", "state", "zip") and obs.value)),
            evidence=[],
            confidence=0.8,  # base confidence; can be refined
            low_confidence=False,
            notes=[],
        )

        locations_by_tax_id[tax_id_value].append(loc.to_dict())

    # --- Tax ID filtering ---
    available_tax_ids: list[str] = []
    filtered_locations: list[dict[str, Any]] = []
    note_parts: list[str] = []

    if tax_id_query:
        if tax_id_query in observed_tax_ids.values():
            # Matching Tax ID found - include only locations for this Tax ID
            available_tax_ids = [tax_id_query]
            query_matched = True
            for tid, locs in locations_by_tax_id.items():
                if tid == tax_id_query:
                    filtered_locations.extend(locs)
                else:
                    note_parts.append(f"Locations for tax ID {tid} excluded (queried: {tax_id_query})")
        else:
            # No matching Tax ID
            available_tax_ids = []
            query_matched = False
            note_parts.append(f"Tax ID {tax_id_query} not found in document. No locations filtered.")
            # Optionally return all locations with a note, or return minimal result
            # Here we return all but marked as no match
            filtered_locations = locations_by_tax_id.get(tax_id_query, [])
            if not filtered_locations:
                # Return minimal result
                return {
                    "status": "no_match",
                    "form_type": form_type or "generic",
                    "provider": {
                        "name": "Unknown",
                        "npi": "",
                        "caqh_id": "",
                        "ssn": "",
                        "individual_npi": "",
                        "group_npi": "",
                        "specialties": [],
                        "board": {"name": None, "expiration": None},
                    },
                    "tax_id_query": tax_id_query,
                    "tax_ids_found": tax_ids_found,
                    "query_matched": False,
                    "available_tax_ids": [],
                    "locations": [],
                    "low_confidence_notes": note_parts,
                    "notes": [f"Tax ID {tax_id_query} not found in document."],
                }

    else:
        # No query specified - return all tax IDs and locations
        available_tax_ids = tax_ids_found
        filtered_locations = []
        for tid, locs in locations_by_tax_id.items():
            filtered_locations.extend(locs)

    # Deduplicate locations by id (keep highest confidence)
    seen_ids: set[str] = set()
    deduped_locations: list[dict[str, Any]] = []
    for loc in filtered_locations:
        lid = loc.get("id", "")
        if lid not in seen_ids:
            seen_ids.add(lid)
            deduped_locations.append(loc)
        else:
            # Merge: keep higher confidence
            existing = next((l for l in deduped_locations if l.get("id") == lid), None)
            if existing and loc.get("confidence", 0) > existing.get("confidence", 0):
                # Replace with higher-confidence version
                idx = next(i for i, l in enumerate(deduped_locations) if l.get("id") == lid)
                deduped_locations[idx] = loc

    # Build provider summary
    # Collect from observations
    def first_obs(field: str, methods: list[str] | None = None) -> str:
        L = by_field.get(field, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else ""

    name_parts: list[str] = []
    if "first_name" in by_field:
        name_parts.append(first_obs("first_name", ["same_line", "widget_hint"]))
    if "last_name" in by_field:
        name_parts.append(first_obs("last_name", ["same_line", "widget_hint"]))
    if "middle_name" in by_field:
        name_parts.append(first_obs("middle_name", ["same_line", "widget_hint"]))

    provider_name = " ".join(name_parts) if name_parts else "Unknown"

    # Specialties
    specialties: list[str] = []
    for sf in ["primary_specialty", "secondary_specialty", "specialty", "taxonomy"]:
        if sf in by_field:
            for o in by_field[sf]:
                if o.value and o.value not in specialties:
                    specialties.append(o.value)

    # Board info
    board_name = first_obs("board_name", ["same_line", "widget_hint", "above"])
    board_expiration = first_obs("board_expiration_date", ["same_line", "widget_hint", "above"])

    # Low confidence notes from observations
    lcn: list[str] = note_parts if note_parts else []
    for field in by_field:
        for obs in by_field[field]:
            if obs.low_confidence:
                lcn.append(f"{obs.field} = {obs.value} (low confidence: {obs.method})")

    # Provider dict
    provider: dict[str, Any] = {
        "name": provider_name,
        "npi": first_obs("individual_npi", ["same_line", "widget_hint"]) or first_obs("group_npi", ["same_line", "widget_hint"]),
        "caqh_id": first_obs("caqh_id", ["same_line", "widget_hint"]),
        "ssn": first_obs("ssn", ["same_line", "widget_hint"]),
        "individual_npi": first_obs("individual_npi", ["same_line", "widget_hint"]),
        "group_npi": first_obs("group_npi", ["same_line", "widget_hint"]),
        "specialties": specialties,
        "board": {
            "name": board_name if board_name else None,
            "expiration": board_expiration if board_expiration else None,
        },
    }

    # Construct final result
    result: dict[str, Any] = {
        "status": "success" if query_matched or not tax_id_query else "no_match",
        "form_type": form_type or "generic",
        "provider": provider,
        "tax_id_query": tax_id_query,
        "tax_ids_found": tax_ids_found,
        "query_matched": query_matched,
        "available_tax_ids": available_tax_ids,
        "locations": deduped_locations,
        "low_confidence_notes": lcn,
        "notes": note_parts if note_parts else [],
    }

    return result
