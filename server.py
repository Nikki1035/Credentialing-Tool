"""Flask server for the Provider OCR Tool.

Provides local-only API endpoints:
  GET /api/health     -> status
  GET /api/forms      -> list available form types with example labels
  POST /api/extract   -> multipart file upload + optional formType + optional taxId
"""

from __future__ import annotations

import os
import re
import uuid
from collections import OrderedDict
from typing import Optional

from flask import Flask, request, jsonify, send_from_directory

from extractor.profiles import (
    extract_form, extract_provider_data, detect_form_type,
    get_form_entry, registry_choices, FORM_REGISTRY,
)
from extractor.resolver import resolve_provider
from extractor.ingest import extract_document, extract_pdf_pages, ExtractionError
from extractor.models import Document

app = Flask(__name__)

# Upload configuration
MAX_FILES = 10
MAX_PAGES = 50
MAX_TOTAL_BYTES = 50 * 1024 * 1024  # 50 MB
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp_uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_uploaded_files(files) -> list[tuple[str, str]]:
    """Save uploaded files to the uploads folder.

    Returns a list of ``(saved_path, original_filename)`` tuples so the API
    can report the user's original file names.
    """
    saved: list[tuple[str, str]] = []
    for idx, f in enumerate(files):
        if not f or not f.filename:
            continue
        data = f.read()
        if len(data) > MAX_TOTAL_BYTES:
            raise ExtractionError(
                f"Uploaded file {idx} exceeds {MAX_TOTAL_BYTES // (1024 * 1024)} MB limit."
            )
        ext = os.path.splitext(f.filename)[1] or ".pdf"
        fname = f"{uuid.uuid4().hex}{ext}"
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        with open(fpath, "wb") as out:
            out.write(data)
        saved.append((fpath, f.filename))
    return saved


def _build_form_type_chooser() -> dict:
    """Return the form-type chooser UI data (registry-driven; reference docs
    are excluded because they carry no provider data)."""
    return {
        "key": "formType",
        "label": "Form Type",
        "options": registry_choices(),
    }


# Canonical provider output fields (the API contract).  Anything a profile
# extracts outside this set is not echoed in ``provider``.
_PROVIDER_FIELDS = [
    # Identity
    "provider_name", "first_name", "last_name", "middle_name", "full_name",
    "degree",
    # NPIs
    "individual_npi", "group_npi", "npi", "npi_1",
    # Specialties / board
    "primary_specialty", "secondary_specialty", "specialty",
    "board_name", "board_expiration_date",
    # License
    "license_number", "license_state", "license_expiration_date",
    "license_status_code", "license_type", "license_issue_date",
    # Demographics
    "dob", "ssn", "gender",
    # Questionnaire flags
    "accepting_new_patients",
    # Primary location (flat) + nested location containers
    "primary_location", "street", "suite", "city", "state", "zip", "county",
    "secondary_location", "secondary_locations", "covering_locations", "taxonomy",
    # Contact
    "phone", "fax", "email", "website", "office_manager", "billing_contact",
    # IDs
    "tax_id", "individual_tax_id", "group_tax_id", "primary_tax_id",
    "caqh_id", "dea_number", "medicaid_id", "medicare_id", "upin",
    # Practice
    "practice_name", "group_name_tax", "group_corporate_name",
    # Alias / AKA / other names
    "alias_name", "aka", "other_first_name", "other_last_name",
    "other_middle_name", "suffix",
    # Handicap accessibility
    "handicap_accessible", "accessibility_features", "parking_accessible",
    "entrance_accessible", "restroom_accessible", "exam_room_accessible",
    "elevator_accessible", "ramp_accessible",
    # Telemedicine / teledentistry
    "telemedicine", "teledentistry",
    # Billing address
    "billing_address", "billing_address_line2", "billing_city", "billing_state",
    "billing_zip", "billing_country", "billing_phone", "billing_fax",
    "billing_email", "billing_contact_title", "w9_billing_address", "w9_name",
]

_LOCATION_VALUE_KEYS = [
    "street", "suite", "city", "state", "zip", "county", "phone", "fax",
    "email", "hours", "group_npi", "tax_id", "practice_name", "office_manager",
    "billing_contact", "back_office_phone", "site_specific_medicaid",
    "group_name_tax", "group_number", "accepting_new_patients", "handicap_accessible",
    "telemedicine", "billing_address", "billing_city", "billing_state",
    "billing_zip", "billing_phone", "billing_fax", "billing_email",
]


def _has_location_data(loc: dict) -> bool:
    return bool(loc) and any(
        (loc.get(k) or "") not in ("", None) for k in _LOCATION_VALUE_KEYS
    )


def _build_provider_info(resolved: dict) -> dict:
    """Merge resolver fields + locations into the flat provider contract."""
    fields = dict(resolved.get("fields") or {})
    locations = resolved.get("locations") or []

    primary = next((l for l in locations if l.get("role") == "primary"), None)
    if primary is None and locations:
        primary = locations[0]
    secondary = [l for l in locations if l.get("role") in ("secondary", "additional")]
    covering = [l for l in locations if l.get("role") == "covering"]

    info: dict = {}
    # Flat scalar fields from the extraction.
    for key in _PROVIDER_FIELDS:
        if key in fields and fields[key] not in (None, "", []):
            info[key] = fields[key]

    if primary and _has_location_data(primary):
        info["primary_location"] = primary
        # The primary location's contact details win over any global pick
        # (home phones / credentialing contacts must not shadow the office).
        for k in ("street", "suite", "city", "state", "zip", "county",
                  "phone", "fax", "email", "office_manager", "billing_contact"):
            if primary.get(k):
                info[k] = primary[k]
    if secondary:
        info["secondary_locations"] = [l for l in secondary if _has_location_data(l)]
    if covering:
        info["covering_locations"] = [l for l in covering if _has_location_data(l)]

    # Tax id fallback: field -> primary location -> single discovered tax id.
    if not info.get("tax_id"):
        if primary and primary.get("tax_id"):
            info["tax_id"] = primary["tax_id"]
        else:
            found = resolved.get("tax_ids_found") or []
            if len(found) == 1:
                info["tax_id"] = found[0]

    # Name aliases.
    if not info.get("provider_name"):
        fn = fields.get("first_name", "")
        ln = fields.get("last_name", "")
        if fn or ln:
            info["provider_name"] = f"{fn} {ln}".strip()
    if info.get("provider_name"):
        info["name"] = info["provider_name"]
        info.setdefault("full_name", info["provider_name"])
    if not info.get("individual_npi") and fields.get("individual_npi"):
        info["individual_npi"] = fields["individual_npi"]
    # Only emit the npi aliases when there is an actual NPI value.
    npi_val = info.get("individual_npi") or info.get("group_npi") or fields.get("individual_npi")
    if npi_val:
        info.setdefault("npi", npi_val)
        info.setdefault("npi_1", npi_val)

    # Specialty count / labelled listing (primary / secondary / one-two-three)
    # and the group-NPI (NPI-2) rollup come from the resolver summary so the
    # UI and exports show them without re-deriving the logic.
    summary = resolved.get("provider") or {}
    for key in ("specialty_count", "specialties_display", "group_npis"):
        val = summary.get(key)
        if val not in (None, "", [], {}):
            info[key] = val

    return info


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def api_health() -> dict:
    """Health check endpoint."""
    return {"status": "ok", "message": "Provider OCR Tool is running"}, 200


@app.get("/api/forms")
def api_forms() -> dict:
    """Return the form-type chooser configuration."""
    return _build_form_type_chooser(), 200


def _flatten(d, prefix="", out=None):
    out = out if out is not None else {}
    if isinstance(d, dict):
        for k, v in d.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            _flatten(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = "" if d is None else (", ".join(str(x) for x in d) if isinstance(d, list) else d)
    return out


# ---------------------------------------------------------------------------
# "Provider Info" sheet: organized, readable provider credentials/contact.
# Sections list (field key, human label); empty fields are skipped so the
# sheet only shows what was actually extracted.  Location address fields are
# intentionally absent — those live on the Locations sheet.
# ---------------------------------------------------------------------------
_PROVIDER_INFO_SECTIONS = [
    ("Identity", [
        ("provider_name", "Provider Name"),
        ("first_name", "First Name"),
        ("last_name", "Last Name"),
        ("middle_name", "Middle Name"),
        ("degree", "Degree"),
        ("suffix", "Suffix"),
        ("dob", "Date of Birth"),
        ("ssn", "SSN"),
        ("gender", "Gender"),
        ("aka", "AKA"),
        ("alias_name", "Alias Name"),
        ("other_first_name", "Other First Name"),
        ("other_middle_name", "Other Middle Name"),
        ("other_last_name", "Other Last Name"),
    ]),
    ("License", [
        ("license_number", "License Number"),
        ("license_state", "License State"),
        ("license_expiration_date", "License Expiration"),
    ]),
    ("DEA", [
        ("dea_number", "DEA Number"),
    ]),
    ("NPIs", [
        ("individual_npi", "Individual NPI (NPI-1)"),
        ("group_npi", "Group NPI (NPI-2)"),
        ("group_npis", "Group NPIs (All Locations)"),
    ]),
    ("Specialty / Board", [
        ("specialties_display", "Specialties"),
        ("specialty_count", "Specialty Count"),
        ("primary_specialty", "Primary Specialty"),
        ("secondary_specialty", "Secondary Specialty"),
        ("specialty", "Specialty"),
        ("taxonomy", "Taxonomy Code"),
        ("board_name", "Board Name"),
        ("board_expiration_date", "Board Expiration"),
    ]),
    ("Practice", [
        ("practice_name", "Practice Name"),
        ("group_corporate_name", "Group / Corporate Name"),
        ("group_name_tax", "Group Name (Tax)"),
    ]),
    ("Identifiers", [
        ("tax_id", "Tax ID"),
        ("caqh_id", "CAQH ID"),
    ]),
    ("Contact", [
        ("phone", "Phone"),
        ("fax", "Fax"),
        ("email", "Email"),
        ("office_manager", "Office Manager"),
        ("billing_contact", "Billing Contact"),
        ("accepting_new_patients", "Accepting New Patients"),
    ]),
    ("Accessibility", [
        ("handicap_accessible", "Handicap Accessible"),
        ("accessibility_features", "Accessibility Features"),
        ("parking_accessible", "Parking Accessible"),
        ("entrance_accessible", "Entrance Accessible"),
        ("restroom_accessible", "Restroom Accessible"),
        ("exam_room_accessible", "Exam Room Accessible"),
        ("elevator_accessible", "Elevator Accessible"),
        ("ramp_accessible", "Ramp Accessible"),
    ]),
    ("Telemedicine", [
        ("telemedicine", "Telemedicine"),
        ("teledentistry", "Teledentistry"),
    ]),
    ("Billing", [
        ("billing_address", "Billing Address"),
        ("billing_address_line2", "Billing Address Line 2"),
        ("billing_city", "Billing City"),
        ("billing_state", "Billing State"),
        ("billing_zip", "Billing ZIP"),
        ("billing_country", "Billing Country"),
        ("billing_phone", "Billing Phone"),
        ("billing_fax", "Billing Fax"),
        ("billing_email", "Billing Email"),
        ("billing_contact_title", "Billing Contact Title"),
        ("w9_billing_address", "W9 Billing Address"),
        ("w9_name", "W9 Name"),
    ]),
]


def _write_provider_info(ws, payloads) -> None:
    """Write the organized 'Provider Info' sheet (one block per provider)."""
    from openpyxl.styles import Font, Alignment
    sec_font = Font(bold=True, size=12)
    prov_font = Font(bold=True, size=14)
    wrap = Alignment(vertical="top", wrap_text=True)
    multi = len(payloads) > 1
    row = 1
    for pl in payloads:
        prov = pl.get("provider") or {}
        if multi:
            name = prov.get("provider_name") or pl.get("fileName") or "Provider"
            ws.cell(row=row, column=1, value=f"Provider: {name}").font = prov_font
            row += 1
        wrote_any = False
        for sec_title, fields in _PROVIDER_INFO_SECTIONS:
            entries = []
            for key, label in fields:
                val = prov.get(key)
                if val is None or val == "" or val == [] or val == {}:
                    continue
                if isinstance(val, (list, tuple)):
                    val = ", ".join(str(x) for x in val if x not in (None, ""))
                val = str(val).strip()
                if not val:
                    continue
                entries.append((label, val))
            if not entries:
                continue
            ws.cell(row=row, column=1, value=sec_title).font = sec_font
            row += 1
            for label, val in entries:
                ws.cell(row=row, column=1, value=label)
                c = ws.cell(row=row, column=2, value=val)
                c.alignment = wrap
                row += 1
            row += 1  # spacer between sections
            wrote_any = True
        if not wrote_any:
            ws.cell(row=row, column=1, value="(no provider info)")
            row += 1
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 64


@app.post("/api/export-excel")
def api_export_excel():
    """Accept a JSON extraction result and return it as .xlsx.

    Sheets: Raw Data (full field/value dump), Provider Info (organized
    credential/contact sections), Locations (one row per location).
    """
    try:
        from io import BytesIO
        from flask import send_file
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
    except Exception as e:
        return {"error": f"Excel export unavailable (openpyxl missing): {e}"}, 500

    payload = request.get_json(silent=True) or {}
    # Support single result or {results:[...]} multi-file shape
    if isinstance(payload.get("results"), list) and payload["results"]:
        payloads = payload["results"]
    else:
        payloads = [payload]
    provider = payloads[0].get("provider") or {}

    wb = Workbook()
    # --- Sheet 1: Raw Data (full flattened field/value dump + metadata) ---
    ws = wb.active
    ws.title = "Raw Data"
    if len(payloads) == 1:
        ws.append(["Field", "Value"])
        for c in ws[1]:
            c.font = Font(bold=True)
        meta = {
            "fileName": payloads[0].get("fileName", ""),
            "formType.key": (payloads[0].get("formType") or {}).get("key", ""),
            "formType.confidence": (payloads[0].get("formType") or {}).get("confidence", ""),
            "formType.inputMode": (payloads[0].get("formType") or {}).get("inputMode", ""),
            "taxIdQuery": payloads[0].get("taxIdQuery") or "",
            "queryMatched": payloads[0].get("queryMatched", ""),
            "taxIdsFound": ", ".join(payloads[0].get("taxIdsFound") or []),
        }
        for k, v in meta.items():
            ws.append([k, v])
        for k, v in sorted(_flatten(provider).items()):
            ws.append([k, v])
        ws.column_dimensions["A"].width = 42
        ws.column_dimensions["B"].width = 70
    else:
        flats = [_flatten(p.get("provider") or {}) for p in payloads]
        cols = sorted({k for f in flats for k in f.keys()})
        ws.append(["#", "fileName"] + cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, (pl, f) in enumerate(zip(payloads, flats), start=1):
            ws.append([i, pl.get("fileName", "")] + [f.get(c, "") for c in cols])
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 30
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)

    # --- Sheet 2: Provider Info (organized credential/contact sections) ---
    ws_info = wb.create_sheet("Provider Info")
    _write_provider_info(ws_info, payloads)

    # --- Sheet 3: Locations (restructured per work.md 0.1.5) ---
    ws2 = wb.create_sheet("Locations")
    # Column order per work.md:
    # 1. Office name (location/practice name, NOT provider first/last name)
    # 2. Group NPI (NOT provider/individual NPI)
    # 3. Tax ID
    # 4. Address (street + suite)
    # 5. City
    # 6. State
    # 7. Zip
    # 8. Phone number
    # 9. Fax number
    # 10. Office manager name
    # 11. Office hours
    # 12. Office email
    # 13. Role (primary / secondary / additional — treat secondary and additional as the same)
    # 14. Confidence rate
    # 15. Page numbers
    headers = ["Office Name", "Group NPI", "Tax ID", "Address", "City", "State", "Zip",
               "Phone", "Fax", "Office Manager", "Office Hours", "Office Email",
               "Role", "Confidence", "Pages"]
    ws2.append(headers)
    for c in ws2[1]:
        c.font = Font(bold=True)

    def _full_address(loc):
        # Street number + street + suite together.
        return " ".join(str(p).strip() for p in
                        (loc.get("street"), loc.get("suite")) if p and str(p).strip())

    def _normalize_role(role: str) -> str:
        """Normalize role: secondary and additional -> secondary."""
        r = (role or "").lower()
        if r in ("additional", "secondary"):
            return "secondary"
        return role or ""

    def _loc_row(prov, tax_id, role, loc, pages="", conf=""):
        # Office name: prefer practice_name from location, fall back to provider's practice_name
        office_name = loc.get("practice_name") or prov.get("practice_name") or ""
        # Group NPI: prefer location's group_npi/group_npis, fall back to provider's group_npi
        group_npis = loc.get("group_npis") or ([loc["group_npi"]] if loc.get("group_npi") else [])
        group_npi = ", ".join(group_npis) if group_npis else (prov.get("group_npi") or "")
        return [
            office_name,
            group_npi,
            tax_id or loc.get("tax_id") or "",
            _full_address(loc),
            loc.get("city", "") or "",
            loc.get("state", "") or "",
            loc.get("zip") or loc.get("zip_code", "") or "",
            loc.get("phone", "") or "",
            loc.get("fax", "") or "",
            loc.get("office_manager", "") or "",
            loc.get("hours", "") or "",
            loc.get("email", "") or "",
            _normalize_role(role),
            conf,
            ", ".join(str(p) for p in (pages or [])),
        ]
    rows = []
    for pl in payloads:
        prov = pl.get("provider") or {}
        pl_rows = []
        for tp in pl.get("taxProfiles") or []:
            for loc in tp.get("locations") or []:
                pl_rows.append(_loc_row(prov, tp.get("taxId") or loc.get("tax_id") or "",
                                        loc.get("role", ""), loc, loc.get("pages") or [], loc.get("confidence", "")))
        if not pl_rows:
            def _has_val(loc):
                return bool(loc) and any(v not in (None, "") for v in loc.values())
            if _has_val(prov.get("primary_location")):
                pl_rows.append(_loc_row(prov, prov.get("tax_id", ""), "primary", prov["primary_location"]))
            for i, loc in enumerate(prov.get("secondary_locations") or []):
                if _has_val(loc):
                    pl_rows.append(_loc_row(prov, prov.get("tax_id", ""), f"secondary_{i+1}", loc))
            if not (prov.get("secondary_locations") or []) and _has_val(prov.get("secondary_location")):
                pl_rows.append(_loc_row(prov, prov.get("tax_id", ""), "secondary", prov["secondary_location"]))
            for loc in prov.get("covering_locations") or []:
                if _has_val(loc):
                    pl_rows.append(_loc_row(prov, prov.get("tax_id", ""), f"covering_{loc.get('location_number','')}", loc))
        rows.extend(pl_rows)
    for r in rows:
        ws2.append(r)
    for col in ws2.columns:
        ws2.column_dimensions[col[0].column_letter].width = 20

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    # Provider-named download: "First Last.xlsx" when every payload in the
    # export resolves to the same provider name; generic otherwise.
    download_name = "provider_extraction.xlsx"
    names = []
    for pl in payloads:
        prov = pl.get("provider") or {}
        nm = str(prov.get("provider_name") or prov.get("full_name")
                 or prov.get("name") or "").strip()
        if not nm:
            nm = " ".join(x for x in (
                str(prov.get("first_name") or "").strip(),
                str(prov.get("last_name") or "").strip()) if x)
        names.append(nm)
    if names and names[0] and all(n == names[0] for n in names):
        safe = re.sub(r'[\\/:*?"<>|]+', " ", names[0])
        safe = re.sub(r"\s+", " ", safe).strip(" .")[:120]
        if safe:
            download_name = safe + ".xlsx"
    return send_file(buf, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     as_attachment=True, download_name=download_name)


@app.post("/api/extract")
def api_extract() -> dict:
    """Extract provider data from uploaded files.

    Multipart form fields:
      - files: one or more PDF/DOCX/image files
      - formType: optional; one of the form-type keys. If omitted, auto-detected.
      - taxId: optional; Tax ID number to filter results by.

    Returns JSON with provider data, Tax ID filtering, and form metadata.
    """
    try:
        # --- Parse multipart ---
        if "files" not in request.files:
            return {"error": "No files uploaded."}, 400

        uploaded_files = request.files.getlist("files")
        if not uploaded_files or all(
            f is None or not f.filename for f in uploaded_files
        ):
            return {"error": "No valid files uploaded."}, 400

        # Limit number of files
        if len(uploaded_files) > MAX_FILES:
            return {
                "error": f"Too many files. Maximum {MAX_FILES} allowed.",
            }, 400

        # Save uploaded files and read data (keep original names for display)
        saved_files = _save_uploaded_files(uploaded_files)
        doc_data_list: list[tuple[bytes, str]] = []
        for fpath, original_name in saved_files:
            with open(fpath, "rb") as f:
                data = f.read()
            doc_data_list.append((data, original_name))

        # Clean up uploaded files
        for fpath, _original in saved_files:
            try:
                os.remove(fpath)
            except Exception:
                pass

        # --- Parse formType and taxId ---
        requested_form_type: Optional[str] = request.form.get("formType", None)
        if requested_form_type == "auto":
            requested_form_type = None
        tax_id_query: Optional[str] = request.form.get("taxId", None)
        # User-declared input style: "auto" | "text" | "handwritten".
        # text       -> embedded text/widgets only, no OCR pass.
        # handwritten-> OCR (and the ink pass) every page.
        input_style = (request.form.get("inputStyle") or "auto").strip().lower()
        if input_style not in ("auto", "text", "handwritten"):
            input_style = "auto"

        # --- Extract from each file ---
        all_results: list[dict] = []
        for data, fname in doc_data_list:
            try:
                # ingest -> Document
                doc = extract_document(data, fname, ocr_mode=input_style)

                # One extraction per document, shared by the resolver.
                extraction = extract_form(doc, form_type=requested_form_type)
                resolved = resolve_provider(
                    doc, tax_id_query=tax_id_query, extraction=extraction
                )

                entry = get_form_entry(extraction.get("form_type"))
                detection = extraction.get("detection", {})
                detected_form_type = extraction.get("form_type", "generic")
                detected_confidence = detection.get("confidence", 1.0)
                input_mode = detection.get("input_mode", "unknown")
                detection_details = detection.get("detection_details", {})
                form_label = entry.get("label", detected_form_type.replace("_", " ").title())
                form_kind = entry.get("kind", "provider")

                # Reference documents carry no provider data.
                if form_kind == "reference" or resolved.get("status") == "reference":
                    all_results.append({
                        "status": "reference",
                        "fileName": fname,
                        "formType": {
                            "key": detected_form_type,
                            "label": form_label,
                            "kind": "reference",
                            "confidence": round(detected_confidence, 3),
                            "requested": requested_form_type or "auto",
                            "inputMode": input_mode,
                            "detectionDetails": detection_details,
                        },
                        "taxIdQuery": tax_id_query,
                        "taxIdsFound": [],
                        "queryMatched": False,
                        "taxProfiles": [],
                        "lowConfidence": [],
                        "notes": resolved.get("notes", []) or [
                            "Reference document — no provider data extracted."
                        ],
                        "provider": {},
                        "reference": resolved.get("reference", {}),
                    })
                    continue

                provider_info = _build_provider_info(resolved)

                merged: dict = {
                    "status": resolved.get("status", "success"),
                    "fileName": fname,
                    "formType": {
                        "key": detected_form_type,
                        "label": form_label,
                        "kind": form_kind,
                        "confidence": round(detected_confidence, 3),
                        "requested": requested_form_type or "auto",
                        "inputMode": input_mode,
                        "detectionDetails": detection_details,
                    },
                    "taxIdQuery": tax_id_query,
                    "taxIdsFound": resolved.get("tax_ids_found", []),
                    "queryMatched": resolved.get("query_matched", False),
                    "taxProfiles": [],
                    "lowConfidence": resolved.get("low_confidence_notes", []),
                    "notes": resolved.get("notes", []),
                    "provider": provider_info,
                }

                # Build taxProfiles from resolved locations grouped by Tax ID.
                # Locations without a Tax ID are grouped under "" (shown as
                # "Unspecified" in the UI) rather than dropped.
                locs = resolved.get("locations", [])
                grouped: "OrderedDict[str, list]" = OrderedDict()
                for loc in locs:
                    grouped.setdefault(loc.get("tax_id") or "", []).append(loc)
                ordered_tids = [t for t in resolved.get("available_tax_ids", []) if t in grouped]
                for t in grouped:
                    if t not in ordered_tids:
                        ordered_tids.append(t)
                tax_profiles: list[dict] = []
                for tid in ordered_tids:
                    tx_locs = grouped[tid]
                    roles = sorted({l.get("role", "additional") for l in tx_locs})
                    confs = [l.get("confidence", 0.8) for l in tx_locs]
                    tax_profiles.append(
                        {
                            "taxId": tid,
                            "roles": roles,
                            "totalLocations": len(tx_locs),
                            "locations": tx_locs,
                            "confidence": round(sum(confs) / len(confs), 3) if confs else 1.0,
                        }
                    )
                merged["taxProfiles"] = tax_profiles

                all_results.append(merged)

            except ExtractionError as e:
                all_results.append(
                    {
                        "error": str(e),
                        "fileName": fname,
                        "formType": {"key": "generic", "label": "Generic", "kind": "provider", "confidence": 0.0, "requested": requested_form_type or "auto"},
                    }
                )
            except Exception as e:
                all_results.append(
                    {
                        "error": f"Unexpected error: {str(e)}",
                        "fileName": fname,
                        "formType": {"key": "generic", "label": "Generic", "kind": "provider", "confidence": 0.0, "requested": requested_form_type or "auto"},
                    }
                )

        # Return results
        if len(all_results) == 1:
            return all_results[0], 200
        return {"results": all_results}, 200

    except ExtractionError as e:
        return {"error": str(e)}, 400
    except Exception as e:
        return {"error": f"Server error: {str(e)}"}, 500


# ---------------------------------------------------------------------------
# Static file serving (public UI)
# ---------------------------------------------------------------------------

@app.route("/public/<path:path>")
def serve_public(path: str) -> str:
    """Serve static files from the public directory."""
    public_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "public"
    )
    # Security: prevent directory traversal
    if ".." in path or path.startswith("/"):
        return jsonify({"error": "Invalid path"}), 400
    if path == "" or path.startswith("/"):
        # Serve index.html as default
        path = "index.html"
    return send_from_directory(public_dir, path)


def _public_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")


@app.route("/")
def index() -> str:
    """Serve the main UI page."""
    return send_from_directory(_public_dir(), "index.html")


@app.route("/app.css")
def serve_css() -> str:
    return send_from_directory(_public_dir(), "app.css")


@app.route("/app.js")
def serve_js() -> str:
    return send_from_directory(_public_dir(), "app.js")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> None:
    """Run the Flask development server."""
    print(f"Starting Provider OCR Tool server at http://{host}:{port}")
    print(f"API endpoints: /api/health, /api/forms, /api/extract")
    print(f"UI at http://{host}:{port}/")
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
