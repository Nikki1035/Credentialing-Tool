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
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tmp_uploads")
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
                    form_type = detect_form_type(doc)

                # Extract provider data using the appropriate profile
                result = extract_provider_data(doc, form_type=form_type, tax_id_query=tax_id_query)

                # Also run the resolver for Tax ID grouping/filtering
                resolved = resolve_provider(doc, tax_id_query=tax_id_query)

                # Merge results: use extract_provider_data for provider fields,
                # resolver for location/tax ID grouping
                # Build provider dict from profiles extraction (form-specific)
                provider_info: dict = {}
                # Common provider fields across profiles
                for key in ["provider_name", "first_name", "last_name", "middle_name",
                           "other_first_name", "other_last_name", "other_middle_name",
                           "individual_npi", "group_npi", "caqh_id", "ssn", "tax_id",
                           "dob", "medicaid_id", "medicaid_state", "medicare_id",
                           "license_number", "license_state", "license_expiration_date",
                           "license_status_code", "license_type", "degree",
                           "practice_name", "board_name", "board_expiration_date"]:
                    if key in result:
                        provider_info[key] = result[key]
                # If provider_name not set, build from first/last name
                if "provider_name" not in provider_info:
                    fn = result.get("first_name", "")
                    ln = result.get("last_name", "")
                    if fn or ln:
                        provider_info["provider_name"] = f"{fn} {ln}".strip()
                # Also add "name" alias for compatibility
                if "provider_name" in provider_info:
                    provider_info["name"] = provider_info["provider_name"]
                
                merged: dict = {
                    "status": resolved.get("status", "success"),
                    "fileName": fname,
                    "formType": {
                        "key": result.get("form_type", form_type or "generic"),
                        "label": result.get("form_type", form_type or "generic").replace(
                            "_", " "
                        ).title(),
                        "confidence": 1.0,
                        "requested": form_type or "auto",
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
        os.path.dirname(os.path.dirname(__file__)), "public"
    )
    # Security: prevent directory traversal
    if ".." in path or path.startswith("/"):
        return jsonify({"error": "Invalid path"}), 400
    if path == "" or path.startswith("/"):
        # Serve index.html as default
        path = "index.html"
    return send_from_directory(public_dir, path)


@app.route("/")
def index() -> str:
    """Serve the main UI page."""
    public_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "public"
    )
    return send_from_directory(public_dir, "index.html")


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
