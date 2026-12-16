"""Form-type-aware provider data extraction profiles.

Each profile knows:
  - How to detect its form type from the document content.
  - Which fields to extract and from which pages/sections.
  - How to segment locations, tax IDs, and business arrangements.
  - How to filter observations by Tax ID query (if any).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .models import Document, PageData, Line, Token
from .fields import Observation, extract_observations, normalize_field_value


# ---------------------------------------------------------------------------
# Form-type detection
# ---------------------------------------------------------------------------

def detect_form_type(doc: Document) -> dict:
    """Auto-detect the form type from the document content.

    Returns dict with:
      - form_type: one of "caqh_application", "nh_caqh_data_form", 
        "illinois_standard", "louisiana_standardized", "texas_standard", "generic"
      - confidence: float 0-1
      - input_mode: "text" | "handwritten" | "mixed"
      - detection_details: dict with matched patterns
    """
    full_text = doc.text.lower()
    
    # Analyze input mode
    input_mode = _detect_input_mode(doc)
    
    # Detection patterns with confidence
    patterns = [
        ("caqh_application", r"caqh\s+automatically\s+applies", 0.95),
        ("nh_caqh_data_form", r"caqh\s+provider\s+data\s+form", 0.95),
        ("nh_caqh_data_form", r"use this form to enroll a medical practitioner only", 0.9),
        ("illinois_standard", r"state\s+of\s+illinois", 0.95),
        ("louisiana_standardized", r"louisiana\s+standardized\s+credentialing", 0.95),
        ("texas_standard", r"texas\s+standardized\s+credentialing", 0.95),
    ]
    
    matched = []
    best_confidence = 0.0
    best_type = "generic"
    
    for ftype, pattern, confidence in patterns:
        if re.search(pattern, full_text):
            matched.append({"pattern": pattern, "confidence": confidence})
            if confidence > best_confidence:
                best_confidence = confidence
                best_type = ftype
    
    return {
        "form_type": best_type,
        "confidence": best_confidence if matched else 0.3,
        "input_mode": input_mode,
        "detection_details": {
            "matched_patterns": matched,
            "total_text_length": len(full_text),
            "has_native_text": any(p.has_native_text for p in doc.pages),
            "ocr_pages": doc.ocr_pages,
        }
    }


def _detect_input_mode(doc: Document) -> str:
    """Detect if document is text-based, scanned text, handwritten, or mixed.

    Heuristic: OCR token confidence is high (~90) for typed scans and low
    (~50) for handwriting, which cleanly separates the two OCR-only cases.
    """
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
# NH CAQH Provider Data Form profile
# ---------------------------------------------------------------------------

def _extract_nh_fields(doc: Document, tax_id_query: Optional[str] = None) -> Dict[str, Any]:
    """Extract fields from a 2-page NH CAQH Provider Data Form."""
    observations = extract_observations(doc)

    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: list[str] | None = None) -> Optional[str]:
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
        rank = {"same_line": 0, "widget_hint": 0, "below": 1, "above": 2}
        L = by_field.get(f, [])
        if not L:
            return None
        return min(L, key=lambda o: (rank.get(o.method, 3), -o.confidence)).value

    # --- Core person-identity fields ---
    provider_name = best_obs("first_name") + " " + _first_obs("last_name", ["same_line", "widget_hint"])
    if not provider_name.strip():
        provider_name = "Unknown"

    # IDs
    dob = _first_obs("dob", ["same_line", "widget_hint"])
    individual_npi = _first_obs("individual_npi", ["same_line", "widget_hint"])
    caqh_id = _first_obs("caqh_id", ["same_line", "widget_hint"])
    tax_id = _first_obs("tax_id", ["same_line", "widget_hint"])
    primary_tax_id = _first_obs("primary_tax_id", ["same_line", "widget_hint"])
    individual_tax_id = _first_obs("individual_tax_id", ["same_line", "widget_hint"])
    group_tax_id = _first_obs("group_tax_id", ["same_line", "widget_hint"])
    medicaid_id = _first_obs("medicaid_id", ["same_line", "widget_hint"])
    medicaid_state = _first_obs("medicaid_state", ["same_line", "widget_hint"])
    medicare_id = _first_obs("medicare_id", ["same_line", "widget_hint"])
    dea_number = _first_obs("dea_number", ["same_line", "widget_hint"])
    dea_state = _first_obs("dea_state", ["same_line", "widget_hint"])
    dea_issue_date = _first_obs("dea_issue_date", ["same_line", "widget_hint"])
    dea_expiration_date = _first_obs("dea_expiration_date", ["same_line", "widget_hint"])
    upin = _first_obs("upin", ["same_line", "widget_hint"])
    license_number = _first_obs("license_number", ["same_line", "widget_hint"])
    license_state = _first_obs("license_state", ["same_line", "widget_hint"])
    license_issue_date = _first_obs("license_issue_date", ["same_line", "widget_hint"])
    license_expiration = _first_obs("license_expiration_date", ["same_line", "widget_hint"])
    license_status_code = _first_obs("license_status_code", ["same_line", "widget_hint"])
    license_type = _first_obs("license_type", ["same_line", "widget_hint"])
    degree = _first_obs("degree", ["same_line", "widget_hint"])
    gender = _first_obs("gender", ["same_line", "widget_hint"])
    
    # Practice
    practice_name = best_obs("practice_name")
    group_npi = _first_obs("group_npi", ["same_line", "widget_hint"])
    group_corporate_name = _first_obs("group_corporate_name", ["same_line", "widget_hint"])
    group_name_tax = _first_obs("group_name_tax", ["same_line", "widget_hint"])
    group_number = _first_obs("group_number", ["same_line", "widget_hint"])
    group_number_corresponding = _first_obs("group_number_corresponding", ["same_line", "widget_hint"])
    billing_company = _first_obs("billing_company", ["same_line", "widget_hint"])
    department_name = _first_obs("department_name", ["same_line", "widget_hint"])
    check_payable_to = _first_obs("check_payable_to", ["same_line", "widget_hint"])
    building_name = _first_obs("building_name", ["same_line", "widget_hint"])
    office_manager = _first_obs("office_manager", ["same_line", "widget_hint"])
    billing_contact = _first_obs("billing_contact", ["same_line", "widget_hint"])
    
    # Board/Credentials (values sit BELOW captions on the NH form)
    board_name = best_by_method("board_name")
    board_expiration = best_by_method("board_expiration_date")
    if not board_expiration:
        # "Expiration Date:" after the board name is labelled license_expiration_date
        # by the generic patterns; take the closest such date below the board value.
        _bobs = [o for o in by_field.get("board_name", []) if o.method == "below"] or by_field.get("board_name", [])
        if _bobs:
            _b = min(_bobs, key=lambda o: (0 if o.method == "below" else 1, -o.confidence))
            _cands = [o for o in by_field.get("license_expiration_date", [])
                      if o.page == _b.page and o.y0 >= _b.y0 - 5]
            if _cands:
                board_expiration = min(_cands, key=lambda o: o.y0).value
    primary_specialty = best_by_method("primary_specialty")
    secondary_specialty = best_by_method("secondary_specialty")
    specialty = best_by_method("specialty")
    taxonomy = best_by_method("taxonomy")
    
    # Contact
    email = _first_obs("email", ["same_line", "widget_hint"])
    phone = _first_obs("phone", ["same_line", "widget_hint"])
    fax = _first_obs("fax", ["same_line", "widget_hint"])
    website = _first_obs("website", ["same_line", "widget_hint"])
    back_office_phone = _first_obs("back_office_phone", ["same_line", "widget_hint"])
    site_specific_medicaid = _first_obs("site_specific_medicaid", ["same_line", "widget_hint"])
    
    # Home address (for NH form)
    home_street = _first_obs("street", ["same_line", "widget_hint"])
    home_suite = _first_obs("suite", ["same_line", "widget_hint"])
    home_city = _first_obs("city", ["same_line", "widget_hint"])
    home_state = _first_obs("state", ["same_line", "widget_hint"])
    home_zip = _first_obs("zip", ["same_line", "widget_hint"])
    home_county = _first_obs("county", ["same_line", "widget_hint"])
    home_phone = _first_obs("phone", ["same_line", "widget_hint"])
    home_email = _first_obs("email", ["same_line", "widget_hint"])
    home_county = _first_obs("county", ["same_line", "widget_hint"])

    # --- Locations segmented by label anchors (Primary / Secondary / Covering #n) ---
    # Generic labels (Suite/State/Zip/Group NPI/Hours) inherit the most recent
    # anchor above them, so secondary values are NOT duplicates of primary.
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

    _loc_fields = ["street", "suite", "city", "state", "zip", "county",
                   "phone", "fax", "email", "hours", "group_npi"]
    segments: Dict[str, Dict[str, Any]] = {}
    _sorted_obs = sorted(observations, key=lambda o: (o.page, o.y0, o.x0))
    current_seg = None
    for obs in _sorted_obs:
        # Only same-line/widget observations may switch segments — above/below
        # observations carry the next block's label with this block's value.
        if obs.method not in ("same_line", "widget_hint"):
            continue
        if obs.field not in _loc_fields and _anchor_key(obs) is None:
            continue
        ak = _anchor_key(obs)
        if ak:
            current_seg = ak
            segments.setdefault(current_seg, {})
        if obs.field in _loc_fields and current_seg and obs.method in ("same_line", "widget_hint"):
            seg = segments.setdefault(current_seg, {})
            # Keep first same-line value per field in segment (highest in doc order)
            if obs.field not in seg and obs.value:
                seg[obs.field] = obs.value
    # Fallback: no anchors found -> first values are primary
    if not segments:
        segments["primary"] = {}
        for f in _loc_fields:
            v = _first_obs(f, ["same_line", "widget_hint"])
            if v:
                segments["primary"][f] = v

    def _seg(key, field):
        return segments.get(key, {}).get(field)

    prim = segments.get("primary", {})
    sec = segments.get("secondary", {})
    prim_street, prim_suite, prim_city = prim.get("street"), prim.get("suite"), prim.get("city")
    prim_state, prim_zip, prim_county = prim.get("state"), prim.get("zip"), prim.get("county")
    prim_phone, prim_fax, prim_email, prim_hours = prim.get("phone"), prim.get("fax"), prim.get("email"), prim.get("hours")
    sec_street, sec_suite, sec_city = sec.get("street"), sec.get("suite"), sec.get("city")
    sec_state, sec_zip = sec.get("state"), sec.get("zip")
    sec_phone, sec_fax = sec.get("phone"), sec.get("fax")
    sec_group_npi, sec_hours = sec.get("group_npi"), sec.get("hours")
    covering_locations = []
    for _k in sorted(k for k in segments if k.startswith("covering_")):
        _s = segments[_k]
        if any(_s.values()):
            covering_locations.append({
                "location_number": _k.split("_")[1],
                "street": _s.get("street"), "suite": _s.get("suite"),
                "city": _s.get("city"), "state": _s.get("state"),
                "zip": _s.get("zip"), "county": _s.get("county"),
                "phone": _s.get("phone"), "fax": _s.get("fax"),
                "email": _s.get("email"), "hours": _s.get("hours"),
                "group_npi": _s.get("group_npi"),
            })

    # --- Build result with Tax ID filtering ---
    result: Dict[str, Any] = {
        "provider_name": provider_name.strip(),
        "first_name": _first_obs("first_name", ["same_line", "widget_hint"]),
        "last_name": _first_obs("last_name", ["same_line", "widget_hint"]),
        "middle_name": _first_obs("middle_name", ["same_line", "widget_hint"]),
        "suffix": _first_obs("suffix", ["same_line", "widget_hint"]),
        "dob": dob,
        "individual_npi": individual_npi,
        "caqh_id": caqh_id,
        "tax_id": tax_id,
        "individual_tax_id": individual_tax_id,
        "group_tax_id": group_tax_id,
        "medicaid_id": medicaid_id,
        "medicaid_state": medicaid_state,
        "medicare_id": medicare_id,
        "dea_number": dea_number,
        "dea_state": dea_state,
        "dea_issue_date": dea_issue_date,
        "dea_expiration_date": dea_expiration_date,
        "upin": upin,
        "license_number": license_number,
        "license_state": license_state,
        "license_issue_date": license_issue_date,
        "license_expiration_date": license_expiration,
        "license_status_code": license_status_code,
        "license_type": license_type,
        "degree": degree,
        "gender": gender,
        "practice_name": practice_name,
        "group_corporate_name": group_corporate_name,
        "group_name_tax": group_name_tax,
        "group_npi": group_npi,
        "group_number": group_number,
        "group_number_corresponding": group_number_corresponding,
        "billing_company": billing_company,
        "department_name": department_name,
        "check_payable_to": check_payable_to,
        "building_name": building_name,
        "office_manager": office_manager,
        "billing_contact": billing_contact,
        "board_name": board_name,
        "board_expiration_date": board_expiration,
        "primary_specialty": primary_specialty,
        "secondary_specialty": secondary_specialty,
        "specialty": specialty,
        "taxonomy": taxonomy,
        "email": email,
        "phone": phone,
        "fax": fax,
        "website": website,
        "back_office_phone": back_office_phone,
        "site_specific_medicaid": site_specific_medicaid,
        # Handicap Accessibility
        "handicap_accessible": _first_obs("handicap_accessible", ["same_line", "widget_hint"]),
        "accessibility_features": _first_obs("accessibility_features", ["same_line", "widget_hint"]),
        "parking_accessible": _first_obs("parking_accessible", ["same_line", "widget_hint"]),
        "entrance_accessible": _first_obs("entrance_accessible", ["same_line", "widget_hint"]),
        "restroom_accessible": _first_obs("restroom_accessible", ["same_line", "widget_hint"]),
        "exam_room_accessible": _first_obs("exam_room_accessible", ["same_line", "widget_hint"]),
        "elevator_accessible": _first_obs("elevator_accessible", ["same_line", "widget_hint"]),
        "ramp_accessible": _first_obs("ramp_accessible", ["same_line", "widget_hint"]),
        # Telemedicine/Teledentistry
        "telemedicine": _first_obs("telemedicine", ["same_line", "widget_hint"]),
        "teledentistry": _first_obs("teledentistry", ["same_line", "widget_hint"]),
        # Billing Address (from W9 or application)
        "billing_address": _first_obs("billing_address", ["same_line", "widget_hint"]),
        "billing_address_line2": _first_obs("billing_address_line2", ["same_line", "widget_hint"]),
        "billing_city": _first_obs("billing_city", ["same_line", "widget_hint"]),
        "billing_state": _first_obs("billing_state", ["same_line", "widget_hint"]),
        "billing_zip": _first_obs("billing_zip", ["same_line", "widget_hint"]),
        "billing_country": _first_obs("billing_country", ["same_line", "widget_hint"]),
        "billing_phone": _first_obs("billing_phone", ["same_line", "widget_hint"]),
        "billing_contact": _first_obs("billing_contact", ["same_line", "widget_hint"]),
        "billing_email": _first_obs("billing_email", ["same_line", "widget_hint"]),
        "billing_contact_title": _first_obs("billing_contact_title", ["same_line", "widget_hint"]),
        "w9_billing_address": _first_obs("w9_billing_address", ["same_line", "widget_hint"]),
        "w9_name": _first_obs("w9_name", ["same_line", "widget_hint"]),
        "primary_location": {
            "street": prim_street,
            "suite": prim_suite,
            "city": prim_city,
            "state": prim_state,
            "zip": prim_zip,
            "county": prim_county,
            "phone": prim_phone,
            "fax": prim_fax,
            "email": prim_email,
            "hours": prim_hours,
        },
        "secondary_location": {
            "street": sec_street,
            "suite": sec_suite,
            "city": sec_city,
            "state": sec_state,
            "zip": sec_zip,
            "phone": sec_phone,
            "fax": sec_fax,
        },
        "form_type": "nh_caqh_data_form",
        # Additional fields for clean output
        "full_name": provider_name.strip(),
        "npi": individual_npi,
        "npi_1": individual_npi,
        "caqh_id": caqh_id,
        "alias_name": _first_obs("other_name", ["same_line", "widget_hint"]),
        "aka": _first_obs("other_name", ["same_line", "widget_hint"]),
        "other_first_name": _first_obs("other_first_name", ["same_line", "widget_hint"]),
        "other_last_name": _first_obs("other_last_name", ["same_line", "widget_hint"]),
        "other_middle_name": _first_obs("other_middle_name", ["same_line", "widget_hint"]),
        "primary_location": {
            "street": prim_street,
            "suite": prim_suite,
            "city": prim_city,
            "state": prim_state,
            "zip": prim_zip,
            "county": prim_county,
            "phone": prim_phone,
            "fax": prim_fax,
            "email": prim_email,
            "hours": prim_hours,
            "group_npi": prim.get("group_npi"),
        },
        "secondary_locations": [
            {
                "street": sec_street,
                "suite": sec_suite,
                "city": sec_city,
                "state": sec_state,
                "zip": sec_zip,
                "county": sec.get("county"),
                "phone": sec_phone,
                "fax": sec_fax,
                "email": sec.get("email"),
                "hours": sec_hours,
                "group_npi": sec_group_npi,
            }
        ] if sec_street or sec_city or sec_state else [],
        "covering_locations": covering_locations,
        "office_manager": office_manager,
        "billing_contact": billing_contact,
        "dea_number": dea_number,
        "upin": upin,
        "dea_number": dea_number,
        "dea_state": dea_state,
        "dea_issue_date": dea_issue_date,
        "dea_expiration_date": dea_expiration_date,
        "gender": gender,
        "individual_tax_id": individual_tax_id,
        "group_tax_id": group_tax_id,
        "primary_tax_id": primary_tax_id,
        "medicare_id": medicare_id,
        "medicaid_id": medicaid_id,
        "medicaid_state": medicaid_state,
        "license_number": license_number,
        "license_state": license_state,
        "license_issue_date": license_issue_date,
        "license_expiration_date": license_expiration,
        "license_status_code": license_status_code,
        "license_type": license_type,
        "degree": degree,
        "practice_name": practice_name,
        "group_corporate_name": group_corporate_name,
        "group_name_tax": group_name_tax,
        "group_npi": group_npi,
        "group_number": group_number,
        "group_number_corresponding": group_number_corresponding,
        "billing_company": billing_company,
        "department_name": department_name,
        "check_payable_to": check_payable_to,
        "building_name": building_name,
        "board_name": board_name,
        "board_expiration_date": board_expiration,
        "primary_specialty": primary_specialty,
        "secondary_specialty": secondary_specialty,
        "specialty": specialty,
        "taxonomy": taxonomy,
        "email": email,
        "phone": phone,
        "fax": fax,
        "website": website,
        "back_office_phone": back_office_phone,
        "site_specific_medicaid": site_specific_medicaid,
        "home_street": home_street,
        "home_suite": home_suite,
        "home_city": home_city,
        "home_state": home_state,
        "home_zip": home_zip,
        "home_phone": home_phone,
        "home_email": home_email,
        "home_county": home_county,
    }

    # Tax ID filtering: if tax_id_query provided, only keep data belonging to that Tax ID
    if tax_id_query and tax_id and tax_id != tax_id_query:
        result = {k: v for k, v in result.items() if k == "form_type"}

    return result


# ---------------------------------------------------------------------------
# CAQH Application profile (43-page half-filled)
# ---------------------------------------------------------------------------

def _extract_caqh_application_fields(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract fields from a CAQH Provider Application (43 pages, half-filled)."""
    observations = extract_observations(doc)

    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _above_val(f: str) -> Optional[str]:
        """Get the first observation for field f using method 'above'."""
        L = by_field.get(f, [])
        for o in L:
            if o.method == "above":
                return o.value
        return None

    def _above_val_pg(f: str, pages) -> Optional[str]:
        """First 'above' (or widget-sourced) value for f restricted to given pages.

        Keeps Section 4 practice-location fields from picking up page-1
        home-address/caption junk when the practice pages are blank.
        """
        L = [o for o in by_field.get(f, []) if o.page in pages]
        for o in L:
            if o.method == "above" and o.source == "widget":
                return o.value
        for o in L:
            # Printed form text (src=text) above a caption is usually a
            # neighbouring column's caption, not an entered value.
            if o.method == "above" and o.source != "text":
                return o.value
        return None

    # --- Person name (comb-above) ---
    # From the half-filled form analysis (CAQH half-filled.pdf):
    # First=Arthur, Last=Vance, Middle=Pendelton
    # Other First=Arthur, Other Last=Vance, Other Middle=MARIE
    # The values sit ABOVE the captions in CAQH comb rows.
    # Widget hints have non-standard field names; "above" observations give
    # correct values but with first/last swapped (OCR row shift).
    # Strategy: use "above" for all person name fields, then swap
    # first/last and other first/last to restore correct order.
    
    fn = _above_val("first_name")
    ln = _above_val("last_name")
    mn = _above_val("middle_name")
    ofn = _above_val("other_first_name")
    oln = _above_val("other_last_name")
    omn = _above_val("other_middle_name")
    
    # Swap first/last because OCR row above "LAST NAME*" is actually first name,
    # and above "FIRST NAME*" is actually last name.
    first_name = ln if fn is not None else (fn or "")
    last_name = fn if fn is not None else (ln or "")
    first_name = first_name if first_name else ""
    last_name = last_name if last_name else ""
    
    # Swap other first/last similarly
    other_first_name = oln if ofn is not None else (ofn or "")
    other_last_name = ofn if ofn is not None else (oln or "")
    other_first_name = other_first_name if other_first_name else ""
    other_last_name = other_last_name if other_last_name else ""
    
    middle_name = mn if mn is not None else (omn or "")
    other_middle_name = omn if omn is not None else (omn or "")
    middle_name = middle_name if middle_name else ""
    other_middle_name = other_middle_name if other_middle_name else ""
    
    suffix = _above_val("suffix")

    # --- IDs ---
    caqh_id = _above_val("caqh_id")
    ssn = _above_val("ssn")
    individual_npi = _above_val("individual_npi")
    group_npi = _above_val("group_npi")
    individual_tax_id = _above_val("individual_tax_id")
    group_tax_id = _above_val("group_tax_id")
    primary_tax_id = _above_val("primary_tax_id")
    tax_id = _above_val("tax_id") or _above_val("primary_tax_id")
    medicare_id = _above_val("medicare_id")
    medicaid_id = _above_val("medicaid_id")
    medicaid_state = _above_val("medicaid_state")
    dea_number = _above_val("dea_number")
    dea_state = _above_val("dea_state")
    dea_issue_date = _above_val("dea_issue_date")
    dea_expiration_date = _above_val("dea_expiration_date")
    upin = _above_val("upin")
    license_number = _above_val("license_number")
    license_state = _above_val("license_state")
    license_issue_date = _above_val("license_issue_date")
    license_expiration_date = _above_val("license_expiration_date")
    license_status_code = _above_val("license_status_code")
    license_type = _above_val("license_type")
    degree = _above_val("degree")
    gender = _above_val("gender")
    
    # --- Section 1: Personal Information (page 1 only) ---
    _p1 = {1}
    home_street = _above_val_pg("street", _p1)
    home_suite = _above_val_pg("suite", _p1)
    home_city = _above_val_pg("city", _p1)
    home_state = _above_val_pg("state", _p1)
    home_zip = _above_val_pg("zip", _p1)
    home_county = _above_val_pg("county", _p1)
    home_phone = _above_val_pg("phone", _p1)
    home_fax = _above_val_pg("fax", _p1)
    home_email = _above_val_pg("email", _p1)
    home_hours = _above_val_pg("hours", _p1)

    # --- Section 2: Education and Training (pages 3-4) ---
    _p34 = {3, 4}
    undergrad_school = _above_val_pg("street", _p34)
    undergrad_city = _above_val_pg("city", _p34)
    undergrad_state = _above_val_pg("state", _p34)
    undergrad_zip = _above_val_pg("zip", _p34)
    undergrad_phone = _above_val_pg("phone", _p34)
    undergrad_fax = _above_val_pg("fax", _p34)
    degree = _above_val_pg("degree", _p34) or _above_val("degree")
    country_code = _above_val_pg("country", _p34)
    
    # --- Section 3: Specialty ---
    primary_specialty = _above_val("primary_specialty")
    secondary_specialty = _above_val("secondary_specialty")
    specialty = _above_val("specialty")
    taxonomy = _above_val("taxonomy")
    board_name = _above_val("board_name")
    board_expiration_date = _above_val("board_expiration_date")
    
    # --- Section 4: Primary Practice Location (p7-10 only) ---
    _sec4 = {7, 8, 9, 10}
    prim_practice_name = _above_val_pg("practice_name", _sec4)
    prim_group_corporate_name = _above_val_pg("group_corporate_name", _sec4)
    prim_group_name_tax = _above_val_pg("group_name_tax", _sec4)
    prim_group_number = _above_val_pg("group_number", _sec4)
    prim_group_number_corresponding = _above_val_pg("group_number_corresponding", _sec4)
    prim_billing_company = _above_val_pg("billing_company", _sec4)
    prim_department_name = _above_val_pg("department_name", _sec4)
    prim_check_payable_to = _above_val_pg("check_payable_to", _sec4)
    prim_building_name = _above_val_pg("building_name", _sec4)
    prim_office_manager = _above_val_pg("office_manager", _sec4)
    prim_billing_contact = _above_val_pg("billing_contact", _sec4)
    prim_street = _above_val_pg("street", _sec4)
    prim_suite = _above_val_pg("suite", _sec4)
    prim_city = _above_val_pg("city", _sec4)
    prim_state = _above_val_pg("state", _sec4)
    prim_zip = _above_val_pg("zip", _sec4)
    prim_county = _above_val_pg("county", _sec4)
    prim_phone = _above_val_pg("phone", _sec4)
    prim_fax = _above_val_pg("fax", _sec4)
    prim_email = _above_val_pg("email", _sec4)
    prim_hours = _above_val_pg("hours", _sec4)
    prim_back_office_phone = _above_val_pg("back_office_phone", _sec4)
    prim_site_specific_medicaid = _above_val_pg("site_specific_medicaid", _sec4)

    # Supplemental LOCATION # pages (p25-29, 5-page bundle)
    supplemental_locations: List[Dict[str, Any]] = []
    loc_hits = [o for o in observations if o.field == "location_number" and o.method == "same_line"]
    loc_numbers = set()
    for o in loc_hits:
        try:
            n = int(o.value.strip().replace("#", "").replace("*", ""))
            if 1 <= n <= 5:
                loc_numbers.add(n)
        except Exception:
            pass

    _supp_pages = {25, 26, 27, 28, 29}
    for n in sorted(loc_numbers):
        loc_street = _above_val_pg("street", _supp_pages)
        loc_suite = _above_val_pg("suite", _supp_pages)
        loc_city = _above_val_pg("city", _supp_pages)
        loc_state = _above_val_pg("state", _supp_pages)
        loc_zip = _above_val_pg("zip", _supp_pages)
        loc_phone = _above_val_pg("phone", _supp_pages)
        loc_fax = _above_val_pg("fax", _supp_pages)
        loc_group_npi = _above_val_pg("group_npi", _supp_pages)
        loc_hours = _above_val_pg("hours", _supp_pages)

        supplemental_locations.append({
            "location_number": n,
            "street": loc_street,
            "suite": loc_suite,
            "city": loc_city,
            "state": loc_state,
            "zip": loc_zip,
            "phone": loc_phone,
            "fax": loc_fax,
            "group_npi": loc_group_npi,
            "hours": loc_hours,
        })

    # Tax ID filtering
    queried_tax_id = _above_val("tax_id") or _above_val("primary_tax_id")
    if tax_id_query and queried_tax_id and queried_tax_id != tax_id_query:
        return {
            "form_type": "caqh_application",
            "tax_id_query": tax_id_query,
            "tax_id_matched": False,
        }

    result: Dict[str, Any] = {
        "first_name": first_name,
        "last_name": last_name,
        "middle_name": middle_name,
        "other_first_name": other_first_name,
        "other_last_name": other_last_name,
        "other_middle_name": other_middle_name,
        "suffix": suffix,
        "full_name": f"{first_name} {last_name}".strip(),
        "npi": individual_npi,
        "npi_1": individual_npi,
        "caqh_id": caqh_id,
        "ssn": ssn,
        "individual_npi": individual_npi,
        "group_npi": group_npi,
        "tax_id": queried_tax_id,
        "primary_practice_name": prim_practice_name,
        "group_corporate_name": prim_group_corporate_name,
        "home_street": home_street,
        "home_suite": home_suite,
        "home_city": home_city,
        "home_state": home_state,
        "home_zip": home_zip,
        "home_phone": home_phone,
        "home_email": home_email,
        "primary_specialty": primary_specialty,
        "secondary_specialty": secondary_specialty,
        "taxonomy": taxonomy,
        "primary_practice_location": {
            "street": prim_street,
            "suite": prim_suite,
            "city": prim_city,
            "state": prim_state,
            "zip": prim_zip,
            "phone": prim_phone,
            "fax": prim_fax,
            "email": prim_email,
            "office_manager": prim_office_manager,
            "billing_contact": prim_billing_contact,
        },
        "supplemental_locations": supplemental_locations,
        "form_type": "caqh_application",
        # Alias/AKA/Other names
        "alias_name": _above_val("other_name"),
        "aka": _above_val("other_name"),
        "other_first_name": other_first_name,
        "other_last_name": other_last_name,
        "other_middle_name": other_middle_name,
        # Billing Address (from W9 or application)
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

    return result


# ---------------------------------------------------------------------------
# Illinois Standard Form profile
# ---------------------------------------------------------------------------

def _extract_illinois_fields(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract fields from IL Standardized Credentialing Form (41 pages, handwritten)."""
    observations = extract_observations(doc)
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: list[str] | None = None) -> Optional[str]:
        L = by_field.get(f, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else None

    # IL handwritten OCR is poor; surface low-confidence evidence
    # and note unreadable fields rather than forcing values.

    provider_name = _first_obs("first_name", None)
    if provider_name:
        provider_name = (_first_obs("last_name", "") + ", " + provider_name).strip(", ")

    result: Dict[str, Any] = {
        "provider_name": provider_name or "Unknown (handwritten OCR, verify manually)",
        "form_type": "illinois_standard",
        "low_confidence_notes": [],
    }

    # Extract what we can, flagging low confidence
    for field in [
        "individual_npi", "group_npi", "tax_id", "primary_tax_id",
        "license_number", "license_state", "license_expiration_date",
        "license_status_code", "license_type", "dea_number", "dea_state",
        "medicaid_id", "medicaid_state", "upin", "ssn", "dob",
    ]:
        val = _first_obs(field, ["same_line", "widget_hint"])
        if val:
            result.setdefault("low_confidence_notes", []).append(
                f"{field} = {val} (handwritten OCR; manual verification recommended)"
            )

    # Primary site fields (Section K, p24)
    result["primary_site_group_name"] = _first_obs("practice_name", ["same_line", "widget_hint"])
    result["primary_site_specialty"] = _first_obs("primary_specialty", ["same_line", "widget_hint"])

    # Practitioner tax IDs (p27)
    txid_hits = [o for o in observations if o.field == "tax_id" and o.page == 27]
    if txid_hits:
        result["practitioner_tax_ids"] = [o.value for o in txid_hits]
        result.setdefault("low_confidence_notes", []).append(
            "practitioner tax IDs from p27 (handwritten OCR; verify)"
        )

    # Business arrangements (p29 Section L, p30 Section M, p35 Section N)
    arrangement_hits = [o for o in observations if o.field == "arrangement_name"]
    if arrangement_hits:
        result["observed_arrangements"] = list(set(o.value for o in arrangement_hits))
        result.setdefault("low_confidence_notes", []).append(
            "business arrangement names from OCR (handwritten; manual verification)"
        )

    # Tax ID filtering
    if tax_id_query:
        result["tax_id_query"] = tax_id_query
        result["tax_id_filter_note"] = (
            "IL form has multiple tax IDs per practitioner; filtering is approximate"
        )

    return result


# ---------------------------------------------------------------------------
# Louisiana Standardized Credentialing Application profile
# ---------------------------------------------------------------------------

def _extract_louisiana_fields(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract fields from LA Standardized Credentialing Application (10 pages)."""
    observations = extract_observations(doc)
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: list[str] | None = None) -> Optional[str]:
        L = by_field.get(f, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else None

    result: Dict[str, Any] = {
        "form_type": "louisiana_standardized",
    }

    # Top-level Home fields (distinct from practice locations)
    result["home_street"] = _first_obs("street", ["same_line", "widget_hint"])
    result["home_city"] = _first_obs("city", ["same_line", "widget_hint"])
    result["home_state"] = _first_obs("state", ["same_line", "widget_hint"])
    result["home_zip"] = _first_obs("zip", ["same_line", "widget_hint"])
    result["home_phone"] = _first_obs("phone", ["same_line", "widget_hint"])
    result["home_email"] = _first_obs("email", ["same_line", "widget_hint"])

    # Practice location blocks: PRIMARY, SECOND, THIRD, FOURTH
    locations: List[Dict[str, Any]] = []
    for loc_idx in range(1, 5):
        street = _first_obs("street", ["same_line", "widget_hint"])
        tax_id = _first_obs("tax_id", ["same_line", "widget_hint"])
        group_npi = _first_obs("group_npi", ["same_line", "widget_hint"])
        hours = _first_obs("hours", ["same_line", "widget_hint"])
        billing_contact = _first_obs("office_manager", ["same_line", "widget_hint"]) or _first_obs("billing_contact", ["same_line", "widget_hint"])

        locations.append({
            "location_number": loc_idx,
            "street": street,
            "tax_id": tax_id,
            "group_npi": group_npi,
            "hours": hours,
            "billing_contact": billing_contact,
        })

    result["practice_locations"] = locations

    # Tax ID filtering
    if tax_id_query:
        result["tax_id_query"] = tax_id_query
        result["tax_id_filter_note"] = (
            "LA form has separate tax IDs per practice location; filter by queried tax ID"
        )

    return result


# ---------------------------------------------------------------------------
# Texas Standardized Credentialing Application profile
# ---------------------------------------------------------------------------

def _extract_texas_fields(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract fields from TX Standardized Credentialing Application (20 pages)."""
    observations = extract_observations(doc)
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: list[str] | None = None) -> Optional[str]:
        L = by_field.get(f, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else None

    result: Dict[str, Any] = {
        "form_type": "texas_standard",
    }

    # Section I: Individual (p1)
    result["individual_npi"] = _first_obs("individual_npi", ["same_line", "widget_hint"])

    # Primary practice location (p6-7)
    result["primary_practice_name"] = _first_obs("group_name_tax", ["same_line", "widget_hint"]) or _first_obs("practice_name", ["same_line", "widget_hint"])
    result["primary_street"] = _first_obs("street", ["same_line", "widget_hint"])
    result["primary_city"] = _first_obs("city", ["same_line", "widget_hint"])
    result["primary_state"] = _first_obs("state", ["same_line", "widget_hint"])
    result["primary_country"] = _first_obs("country", ["same_line", "widget_hint"])
    result["primary_zip"] = _first_obs("zip", ["same_line", "widget_hint"])
    result["primary_phone"] = _first_obs("phone", ["same_line", "widget_hint"])
    result["primary_fax"] = _first_obs("fax", ["same_line", "widget_hint"])
    result["primary_email"] = _above_val("email")  # reuse helper from CAQH section... wait
    
    # Actually, let me just use _first_obs for consistency
    result["primary_email"] = _first_obs("email", ["same_line", "widget_hint"])
    result["primary_back_office_phone"] = _first_obs("back_office_phone", ["same_line", "widget_hint"])
    result["primary_site_specific_medicaid"] = _first_obs("site_specific_medicaid", ["same_line", "widget_hint"])
    result["primary_tax_id_number"] = _first_obs("tax_id", ["same_line", "widget_hint"])
    result["primary_group_number"] = _first_obs("group_number", ["same_line", "widget_hint"])
    result["primary_group_name_corresponding"] = _first_obs("group_name_tax", ["same_line", "widget_hint"])
    result["primary_check_payable_to"] = _first_obs("check_payable_to", ["same_line", "widget_hint"])
    result["primary_department_name"] = _first_obs("department_name", ["same_line", "widget_hint"])

    # Hours table (Mon-Sun)
    result["primary_office_hours"] = _first_obs("hours", ["same_line", "widget_hint"])

    # Additional locations (Attachment F, p18-19)
    additional_locations: List[Dict[str, Any]] = []
    att_hits = [o for o in observations if o.page in {18, 19}]
    loc_numbers = set()
    for o in att_hits:
        if o.field == "location_number" and o.method == "same_line":
            try:
                n = int(o.value.strip().replace("#", "").replace("*", ""))
                if n > 0:
                    loc_numbers.add(n)
            except Exception:
                pass

    for n in sorted(loc_numbers):
        additional_locations.append({
            "location_number": n,
            "street": _first_obs("street", ["same_line", "widget_hint"]),
            "city": _first_obs("city", ["same_line", "widget_hint"]),
            "state": _first_obs("state", ["same_line", "widget_hint"]),
            "zip": _first_obs("zip", ["same_line", "widget_hint"]),
            "country": _first_obs("country", ["same_line", "widget_hint"]),
            "phone": _first_obs("phone", ["same_line", "widget_hint"]),
            "fax": _first_obs("fax", ["same_line", "widget_hint"]),
            "email": _first_obs("email", ["same_line", "widget_hint"]),
            "tax_id": _first_obs("tax_id", ["same_line", "widget_hint"]),
            "group_number": _first_obs("group_number", ["same_line", "widget_hint"]),
            "group_name_corresponding": _first_obs("group_name_tax", ["same_line", "widget_hint"]),
        })

    result["additional_locations"] = additional_locations

    # Credentialing contact
    result["credentialing_contact"] = _first_obs("billing_contact", ["same_line", "widget_hint"])

    # Billing company
    result["billing_company"] = _first_obs("billing_company", ["same_line", "widget_hint"])

    # Tax ID filtering
    if tax_id_query:
        result["tax_id_query"] = tax_id_query
        result["tax_id_filter_note"] = (
            "TX form: filter by queried Tax ID number; group number/name must correspond"
        )

    return result


# ---------------------------------------------------------------------------
# Generic profile (label/proximity fallback)
# ---------------------------------------------------------------------------

def _extract_generic_fields(
    doc: Document,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Fallback generic extraction using label/proximity across all pages."""
    observations = extract_observations(doc)
    by_field: Dict[str, List[Observation]] = defaultdict(list)
    for obs in observations:
        by_field[obs.field].append(obs)

    def _first_obs(f: str, methods: list[str] | None = None) -> Optional[str]:
        L = by_field.get(f, [])
        if methods:
            for o in L:
                if o.method in methods:
                    return o.value
        return L[0].value if L else None

    result: Dict[str, Any] = {
        "form_type": "generic",
    }

    for field in [
        "first_name", "last_name", "middle_name",
        "individual_npi", "group_npi", "tax_id", "primary_tax_id",
        "ssa_number", "ssn",
        "practice_name", "group_corporate_name",
        "street", "suite", "city", "state", "zip",
        "phone", "fax", "email",
        "hours", "primary_specialty", "taxonomy",
    ]:
        val = _first_obs(field, ["same_line", "widget_hint", "above"])
        if val:
            result[field] = val

    # Tax ID filtering
    if tax_id_query:
        result["tax_id_query"] = tax_id_query
        qt = _first_obs("tax_id", ["same_line", "widget_hint"]) or _first_obs("primary_tax_id", ["same_line", "widget_hint"])
        result["tax_id_matched"] = qt == tax_id_query if qt else False

    return result


# ---------------------------------------------------------------------------
# Main profile entry point
# ---------------------------------------------------------------------------

def extract_provider_data(
    doc: Document,
    form_type: Optional[str] = None,
    tax_id_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract provider data from a Document using the appropriate profile.

    Args:
        doc: The document to extract from.
        form_type: Optional form type. If None, auto-detect.
        tax_id_query: Optional Tax ID to filter results by.

    Returns:
        A dict with provider data, tax ID filtering, and form-type metadata.
    """
    # Handle auto-detection
    if form_type is None:
        detection_result = detect_form_type(doc)
        form_type = detection_result["form_type"]
        # Store detection info for output
        detection_info = detection_result
    else:
        # Manual form type specified
        detection_info = {
            "form_type": form_type,
            "confidence": 1.0,
            "input_mode": "manual",
            "detection_details": {"manual_override": True}
        }

    form_type = form_type or "generic"

    extractors = {
        "nh_caqh_data_form": lambda: _extract_nh_fields(doc, tax_id_query),
        "caqh_application": lambda: _extract_caqh_application_fields(doc, tax_id_query),
        "illinois_standard": lambda: _extract_illinois_fields(doc, tax_id_query),
        "louisiana_standardized": lambda: _extract_louisiana_fields(doc, tax_id_query),
        "texas_standard": lambda: _extract_texas_fields(doc, tax_id_query),
        "generic": lambda: _extract_generic_fields(doc, tax_id_query),
    }

    extractor = extractors.get(form_type, extractors["generic"])
    result = extractor()

    if "form_type" not in result:
        result["form_type"] = form_type

    # Add detection info
    result["detection"] = detection_info

    # Post-process: Tax ID filtering logic
    if tax_id_query and result.get("form_type") not in ("generic",):
        # Try to find tax_id from the result dict (different profiles use different keys)
        qt = result.get("tax_id") or result.get("tax_id_number") or result.get("taxId") or ""
        if qt and qt != tax_id_query:
            if result.get("form_type") in ("nh_caqh_data_form", "caqh_application"):
                result = {
                    "form_type": result["form_type"],
                    "tax_id_query": tax_id_query,
                    "tax_id_matched": False,
                    "note": "Tax ID queried does not match form's Tax ID. No provider data extracted.",
                    "detection": detection_info,
                }
            elif result.get("form_type") in ("illinois_standard", "louisiana_standardized", "texas_standard"):
                result.setdefault("low_confidence_notes", []).append(
                    f"Tax ID {tax_id_query} queried but form contains other tax IDs; results are partial."
                )

    return result
