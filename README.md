# Provider OCR Tool

**Local-only, label/layout-aware provider-data extraction tool** for CAQH and state credentialing forms.

> **Important**: All processing stays on `127.0.0.1:5000`. No external or cloud calls are made. Uploaded files are processed locally and deleted after extraction.

---

## Overview

Extracts provider identity and every practice location from credentialing forms, driven by **field labels and content — never page numbers or fixed positions** — so shuffled / jumbled page order does not change the result. Returns data grouped by Tax ID, with a single global Tax ID assigned to locations that have none of their own.

### Supported forms (auto-detected)

| Form type key | Form | Kind |
|---|---|---|
| `caqh_application` | CAQH Provider Application (Std. App. v5/v6, paper + widget versions) | provider |
| `nh_caqh_data_form` | NH Care BH Care CAQH Provider Data Form | provider |
| `kentucky_kaper` | Kentucky KAPER-1 Provider Evaluation / Reevaluation | provider |
| `louisiana_standardized` | Louisiana Standardized Credentialing Application | provider |
| `texas_standard` | Texas Standardized Credentialing Application (LHL-234) | provider |
| `oklahoma_uniform` | Oklahoma Uniform Credentialing Application | provider |
| `mississippi_participating` | Mississippi Participating Physician Application | provider |
| `north_carolina_uniform` | North Carolina Uniform Provider Credentialing Application | provider |
| `new_jersey_mc5` | New Jersey MC-5 Universal Physician Application | provider |
| `new_jersey_mc6` | New Jersey MC-6 Physician Recredentialing Application | provider |
| `illinois_standard` | Illinois Uniform Health Care & Hospital Credentials Form (Appendix A) | provider |
| `illinois_recredentialing` | Illinois Uniform Recredentialing Form (Appendix B) | provider |
| `illinois_update` | Illinois Uniform Updating Form (Appendix C) | provider |
| `oregon_application` | Oregon Practitioner Credentialing Application (MSC 9048) | provider |
| `oregon_recredentialing` | Oregon Practitioner Recredentialing Application (MSC 9048R) | provider |
| `generic` | Label-driven fallback for anything else | provider |
| `kentucky_code_lists` | Kentucky KAPER-1 Code Lists | **reference** |
| `louisiana_bulletin` | Louisiana Bulletin – Standardized Credentialing Update | **reference** |
| `new_jersey_instructions` | New Jersey MC-5 / MC-6 Instructions | **reference** |
| `caqh_quick_reference` | CAQH Quick Reference Guide | **reference** |

**Reference documents** (code lists, bulletins, instruction guides) are detected and reported with `formType.kind = "reference"` and carry no provider data.

---

## Features

| Feature | Description |
|---|---|
| **Label-driven extraction** | Values are read from positioned text relative to their printed label (same-line / above / below) or from AcroForm widget field-name hints. No page-number or absolute-position dependencies. |
| **Weighted form detection** | Each registry entry has weighted detection patterns; the best score wins with tie-breaks encoded by registry order. Returns `confidence` and `inputMode` (`text` / `text_scanned` / `handwritten` / `mixed`). |
| **Page-order independence** | Locations are segmented by document-order heading/label anchors (`Primary Practice Location`, `Secondary Office`, `LOCATION # N`, `Attachment F – Other Practice Locations`, `Section H/I …`), so shuffled pages yield identical results. |
| **Tax ID handling** | Normalises every Tax ID to `XX-XXXXXXX`. Each location keeps its own Tax ID; a single global provider Tax ID is assigned to locations that have none. A queried Tax ID that is not found returns `status = "no_match"` with a blanked provider. |
| **Widget vs. chrome** | On AcroForm PDFs the native text layer is form chrome; entered values come from widgets/OCR, so text-source observations are dropped to keep blank forms clean. |
| **Multiple locations** | Primary, secondary, additional and covering #1–N, grouped into `taxProfiles` (locations without a Tax ID appear under `taxId: ""`, shown as "Unspecified"). |
| **Exports** | Excel (`.xlsx`, Provider + Locations sheets), CSV (legacy Provider-Data-Manager columns), and JSON. |
| **Local-only** | Flask server on `127.0.0.1:5000`; uploads deleted after extraction. |

---

## Requirements

- Python 3.10+
- See `requirements.txt` (Flask, PyMuPDF, pytesseract, openpyxl, Pillow).
- Tesseract OCR installed and on `PATH` (auto-configured by `extractor/ingest.py` on Windows).
- Ghostscript (optional, for some PDF conversions).

---

## Quick Start

```bash
pip install -r requirements.txt

# Windows: make sure Tesseract is on PATH, e.g.
#   set PATH=%PATH%;C:\Program Files\Tesseract-OCR

python server.py
# Open http://127.0.0.1:5000
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | `{"status": "ok"}` |
| `/api/forms` | GET | Registry-driven form-type chooser (provider forms + generic; reference docs excluded) |
| `/api/extract` | POST | Multipart: `files` (one or more PDF/DOCX/image), optional `formType`, optional `taxId` |
| `/api/export-excel` | POST | JSON extraction result(s) → `.xlsx` |

**Response shape** (single file; multiple files return `{"results": [...]}`):

```json
{
  "status": "success",
  "fileName": "form.pdf",
  "formType": {
    "key": "nh_caqh_data_form",
    "label": "NH CAQH Provider Data Form",
    "kind": "provider",
    "confidence": 0.97,
    "requested": "auto",
    "inputMode": "text_scanned",
    "detectionDetails": { "matched_patterns": [ … ], "ocr_pages": [1, 2] }
  },
  "taxIdQuery": "74-1234567",
  "taxIdsFound": ["74-1234567"],
  "queryMatched": true,
  "taxProfiles": [
    {
      "taxId": "74-1234567",
      "roles": ["primary", "secondary"],
      "totalLocations": 2,
      "locations": [ … ],
      "confidence": 0.9
    }
  ],
  "lowConfidence": [ … ],
  "notes": [ … ],
  "provider": {
    "name": "Jane Doe", "first_name": "Jane", "last_name": "Doe",
    "individual_npi": "1982736450", "tax_id": "74-1234567",
    "primary_location": { "street": "…", "city": "…", "state": "…", "zip": "…" },
    "secondary_locations": [ … ]
  }
}
```

Reference documents return `status: "reference"`, `formType.kind: "reference"`, an empty `provider`, and a `reference` metadata block.

### Provider output contract

`provider` contains the agreed field set:

- **Identity** — `provider_name`/`full_name`, `first_name`, `last_name`, `middle_name`, `suffix`, `degree`, `dob`, `ssn`, `gender`
- **Identifiers** — `individual_npi`, `group_npi`, `npi`, `caqh_id`, `dea_number`, `license_number`, `license_state`, `license_expiration_date`
- **Specialties / board** — `primary_specialty`, `secondary_specialty`, `specialty`, `taxonomy`, `board_name`, `board_expiration_date`
- **Practice** — `practice_name`, `group_name_tax`, `group_corporate_name` (group/business name)
- **Alias** — `alias_name`, `aka`, `other_first_name`, `other_last_name`, `other_middle_name`
- **Contact** — `phone`, `fax`, `email`, `office_manager`, `billing_contact`, `website`
- **Questionnaire flags** — `accepting_new_patients`, `handicap_accessible` (+ accessibility feature flags), `telemedicine`, `teledentistry`
- **Billing** — `billing_address`, `billing_city`, `billing_state`, `billing_zip`, `billing_phone`, `billing_fax`, `billing_email`, `w9_*`
- **Locations** — `primary_location`, `secondary_locations`, `covering_locations`, and flat `street`/`suite`/`city`/`state`/`zip`/`county`

Each **location** carries its own `tax_id`, `group_npi`, address, `phone`/`fax`/`email`, `hours`, `practice_name` (location/group name), `office_manager`, and — when the form scopes them per location — `accepting_new_patients`, `handicap_accessible`, `telemedicine`, and billing fields. Optional per-location values are emitted **only when present** (blank ones are omitted, never fabricated).

Previously-removed fields (`individual_tax_id`, `group_tax_id`, `primary_tax_id`, `upin`, `group_number`, `billing_company`, `department_name`, `check_payable_to`, `building_name`, `home_*`, telemedicine hours/consent/platform/capabilities) remain **out** of the output.

---

## Extraction Architecture

```
ingest → lines/geometry → label-anchored observations →
registry detection → heading/label location segmentation →
Tax-ID resolution + provider summary → server merge → UI / exports
```

1. **Ingestion** (`ingest.py`): native text + AcroForm widget values + OCR (Tesseract psm 6 full-page, psm 11 coloured-ink-only). Every widget (incl. empty ones) is recorded in `metadata["checkboxes"]`.

2. **Line segmentation** (`models.py`): tokens clustered into visual lines by vertical overlap / centre-y.

3. **Observations** (`labels.py` + `fields.py`): canonical label regexes locate labels on each line; values are read same-line, above, below, or from widget field-name hints. Hint names are normalised (`p4_Last`, `topmostSubform[0].Page1[0].…`, `LastName1a`, `City_2`, CamelCase, OCR fragments). Checkbox/radio hints are excluded. Per-field validators reject boilerplate, caption phrases, option lists and instruction fragments.

4. **Registry + detection** (`profiles.py`): `FORM_REGISTRY` is the single source of truth (key, label, family, kind, trust-hints mode, weighted patterns, extractor). `detect_form_type` scores every entry and tie-breaks by registry order.

5. **Segmentation** (`profiles.py`): locations are grouped by document-order heading/label anchors — never absolute pages. On AcroForm PDFs, text-source observations are dropped (they are form chrome); widget/OCR observations carry the values.

6. **Resolution** (`resolver.py`): consumes the precomputed extraction once (no double extraction), normalises Tax IDs, assigns a single global Tax ID to unassigned locations, filters by the queried Tax ID, and builds the provider summary.

7. **Server** (`server.py`): registry-driven chooser, one extraction per document, reference-doc handling, `taxProfiles` grouping (including an "Unspecified" group), Excel/CSV/JSON exports.

---

## Known limitations

- **Widget-less paper forms** — the printable CAQH Std. App., NJ MC-5/MC-6, NC and MS — have no AcroForm signal, so a *blank* upload can still surface printed instruction fragments (and occasionally a placeholder "name"). Filled copies — scanned (→ OCR) or digitally typed — extract normally. The fillable AcroForm versions (CAQH widget application, TX, LA, OK, OR, IL, KY, NH) extract clean when blank.
- **Handwritten OCR** quality is inherently limited; low-confidence values are surfaced with evidence rather than forced.
- Detection confidence reflects printed-text markers; a heavily altered form may need a manual `formType`.

---

## License

Internal use.