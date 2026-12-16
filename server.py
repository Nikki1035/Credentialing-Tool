"""Flask server for the Provider OCR Tool.

Provides local-only API endpoints:
  GET /api/health     -> status
  GET /api/forms      -> list available form types with example labels
  POST /api/extract   -> multipart file upload + optional formType + optional taxId
"""

from __future__ import annotations

import os
import uuid
from typing import Optional

from flask import Flask, request, jsonify, send_from_directory

from extractor.profiles import extract_provider_data, detect_form_type
from extractor.resolver import resolve_provider
from extractor.ingest import extract_pdf_pages, ExtractionError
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

def _save_uploaded_files(files) -> list[str]:
    """Save uploaded files to the uploads folder. Returns list of filenames."""
    saved: list[str] = []
    for idx, f in enumerate(files):
        if not f or not f.filename:
            continue
        # Read the binary data
        data = f.read()
        if len(data) > MAX_TOTAL_BYTES:
            raise ExtractionError(
                f"Uploaded file {idx} exceeds {MAX_TOTAL_BYTES // (1024 * 1024)} MB limit."
            )
        # Unique filename
        ext = os.path.splitext(f.filename)[1] or ".pdf"
        fname = f"{uuid.uuid4().hex}{ext}"
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        with open(fpath, "wb") as out:
            out.write(data)
        saved.append(fname)
    return saved


def _build_form_type_chooser() -> dict:
    """Return the form-type chooser UI data."""
    return {
        "key": "formType",
        "label": "Form Type",
        "options": [
            {"key": "caqh_application", "label": "CAQH Provider Application"},
            {"key": "nh_caqh_data_form", "label": "NH CAQH Provider Data Form"},
            {"key": "illinois_standard", "label": "Illinois Standard Form"},
            {"key": "louisiana_standardized", "label": "Louisiana Standardized Credentialing Application"},
            {"key": "texas_standard", "label": "Texas Standardized Credentialing Application"},
            {"key": "generic", "label": "Generic / Auto-detect"},
        ],
    }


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


@app.post("/api/export-excel")
def api_export_excel():
    """Accept a JSON extraction result and return it as .xlsx.

    Sheets: Provider (field/value), Locations (one row per location).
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
    # --- Sheet 1: Provider ---
    ws = wb.active
    ws.title = "Provider"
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

    # --- Sheet 2: Locations (old export columns first, then extra real fields) ---
    ws2 = wb.create_sheet("Locations")
    headers = ["First Name", "Last Name", "AKA", "NPI", "Tax ID", "Address",
               "City", "State", "Zip", "Phone", "Fax", "Office Hours",
               "Suite", "County", "Email", "Group NPIs", "Role", "Pages", "Confidence"]
    ws2.append(headers)
    for c in ws2[1]:
        c.font = Font(bold=True)
    def _loc_row(prov, tax_id, role, loc, pages="", conf=""):
        return [
            prov.get("first_name") or "", prov.get("last_name") or "",
            prov.get("aka") or prov.get("alias_name") or "",
            prov.get("individual_npi") or prov.get("npi") or "",
            tax_id or "", loc.get("street", "") or "",
            loc.get("city", "") or "", loc.get("state", "") or "",
            loc.get("zip") or loc.get("zip_code", "") or "", loc.get("phone", "") or "",
            loc.get("fax", "") or "", loc.get("hours", "") or "",
            loc.get("suite", "") or "", loc.get("county", "") or "",
            loc.get("email", "") or "",
            ", ".join(loc.get("group_npis") or []) or (loc.get("group_npi") or ""),
            role or "", ", ".join(str(p) for p in (pages or [])), conf,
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
    return send_file(buf, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     as_attachment=True, download_name="provider_extraction.xlsx")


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

        # Save uploaded files and read data
        saved_filenames = _save_uploaded_files(uploaded_files)
        doc_data_list: list[tuple[bytes, str]] = []
        for fname in saved_filenames:
            fpath = os.path.join(UPLOAD_FOLDER, fname)
            with open(fpath, "rb") as f:
                data = f.read()
            doc_data_list.append((data, fname))

        # Clean up uploaded files
        for fname in saved_filenames:
            try:
                os.remove(os.path.join(UPLOAD_FOLDER, fname))
            except Exception:
                pass

        # --- Parse formType and taxId ---
        form_type: Optional[str] = request.form.get("formType", None)
        tax_id_query: Optional[str] = request.form.get("taxId", None)

        # --- Extract from each file ---
        all_results: list[dict] = []
        for data, fname in doc_data_list:
            try:
                # ingest -> Document
                doc = extract_pdf_pages(data, fname)

                # Optional: if formType is "auto", detect it
                if form_type == "auto" or form_type is None:
                    form_type = None  # Let extract_provider_data handle auto-detection

                # Extract provider data using the appropriate profile (handles auto-detection)
                result = extract_provider_data(doc, form_type=form_type, tax_id_query=tax_id_query)

                # Also run the resolver for Tax ID grouping/filtering
                resolved = resolve_provider(doc, tax_id_query=tax_id_query)

                # Merge results: use extract_provider_data for provider fields,
                # resolver for location/tax ID grouping
                # Build provider dict from profiles extraction (form-specific)
                provider_info: dict = {}
                # EXACT FIELDS REQUESTED - Clean output with all required fields
                for key in [
                    # Identity
                    "provider_name", "first_name", "last_name", "middle_name", "full_name",
                    # NPIs
                    "individual_npi", "group_npi", "npi", "npi_1",
                    # Specialties
                    "primary_specialty", "secondary_specialty", "specialty",
                    "board_name", "board_expiration_date",
                    # License
                    "license_number", "license_state", "license_expiration_date",
                    # Demographics
                    "dob", "ssn", "gender",
                    # Primary location
                    "primary_location", "street", "suite", "city", "state", "zip", "county",
                    # Secondary locations
                    "secondary_location", "secondary_locations", "covering_locations", "taxonomy",
                    # Contact
                    "phone", "fax", "email", "office_manager", "billing_contact",
                    # IDs
                    "tax_id", "caqh_id", "dea_number",
                    # Practice
                    "practice_name", "group_name_tax",
                    # Alias/AKA/Other names
                    "alias_name", "aka", "other_first_name", "other_last_name", "other_middle_name",
                    "suffix",
                    # Handicap Accessibility
                    "handicap_accessible", "accessibility_features", "parking_accessible",
                    "entrance_accessible", "restroom_accessible", "exam_room_accessible",
                    "elevator_accessible", "ramp_accessible",
                    # Telemedicine/Teledentistry
                    "telemedicine", "teledentistry",
                    # Billing Address (from W9 or application)
                    "billing_address", "billing_address_line2", "billing_city",
                    "billing_state", "billing_zip", "billing_country",
                    "billing_phone", "billing_contact", "billing_email",
                    "billing_contact_title", "w9_billing_address", "w9_name",
                ]:
                    if key in result:
                        provider_info[key] = result[key]
                # Map profile-specific location keys to the common output shape
                if "primary_location" not in provider_info and result.get("primary_practice_location"):
                    provider_info["primary_location"] = result["primary_practice_location"]
                if not provider_info.get("secondary_locations") and result.get("supplemental_locations"):
                    provider_info["secondary_locations"] = [
                        loc for loc in result["supplemental_locations"]
                        if any(v for v in loc.values() if v not in (None, ""))
                    ]
                # If provider_name not set, build from first/last name
                if "provider_name" not in provider_info:
                    fn = result.get("first_name", "")
                    ln = result.get("last_name", "")
                    if fn or ln:
                        provider_info["provider_name"] = f"{fn} {ln}".strip()
                # Also add "name" alias for compatibility
                if "provider_name" in provider_info:
                    provider_info["name"] = provider_info["provider_name"]
                
                # Extract detection info from result
                detection = result.get("detection", {})
                detected_form_type = detection.get("form_type", result.get("form_type", "generic"))
                detected_confidence = detection.get("confidence", 1.0)
                input_mode = detection.get("input_mode", "unknown")
                detection_details = detection.get("detection_details", {})
                
                merged: dict = {
                    "status": resolved.get("status", "success"),
                    "fileName": fname,
                    "formType": {
                        "key": detected_form_type,
                        "label": detected_form_type.replace("_", " ").title(),
                        "confidence": round(detected_confidence, 3),
                        "requested": form_type or "auto",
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

                # Build taxProfiles from resolved locations grouped by tax ID
                tax_profiles: list[dict] = []
                for tax_id_val in resolved.get("available_tax_ids", []):
                    # Get locations for this tax ID
                    tx_locs = [
                        loc
                        for loc in resolved.get("locations", [])
                        if loc.get("tax_id") == tax_id_val
                    ]
                    # Get roles for this tax ID
                    roles: set[str] = set()
                    for loc in tx_locs:
                        roles.add(loc.get("role", "additional"))
                    tax_profiles.append(
                        {
                            "taxId": tax_id_val,
                            "roles": sorted(roles),
                            "totalLocations": len(tx_locs),
                            "locations": tx_locs,
                            "confidence": 1.0,
                        }
                    )
                merged["taxProfiles"] = tax_profiles

                all_results.append(merged)

            except ExtractionError as e:
                all_results.append(
                    {
                        "error": str(e),
                        "fileName": fname,
                        "formType": {"key": "generic", "label": "Generic", "confidence": 0.0, "requested": form_type or "auto"},
                    }
                )
            except Exception as e:
                all_results.append(
                    {
                        "error": f"Unexpected error: {str(e)}",
                        "fileName": fname,
                        "formType": {"key": "generic", "label": "Generic", "confidence": 0.0, "requested": form_type or "auto"},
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
