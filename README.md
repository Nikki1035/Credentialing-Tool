# Provider OCR Tool

**Local-only, label/layout-aware provider-data extraction tool** for CAQH/state credentialing forms.

> **Important**: All processing stays on `127.0.0.1:5000`. No external or cloud calls are made. Uploaded files are processed locally and deleted after extraction.

---

## Overview

Extracts provider identity and all tax-specific location details from credentialing forms, returning only data tied to the requested Tax ID. Handles multiple locations (primary, secondary, covering, additional), cross-page associations, and varied provider name formats. Designed for the following form types:

- **CAQH Provider Application** (43 pages, native/widgets)
- **NH CAQH Provider Data Form** (2-page OCR-only)
- **Illinois Standard Form** (41 pages, handwritten)
- **Louisiana Standardized Credentialing Application** (10 pages)
- **Texas Standardized Credentialing Application** (20 pages)
- **Generic / Auto-detect** fallback

---

## Features

| Feature | Description |
|---|---|
| **Field extraction** | Label-anchored, not fixed coordinates. Fields may appear on separate pages in any order. |
| **Form detection** | Auto-detects form type from content (CAQH, NH, IL, LA, TX, generic). |
| **Tax ID filtering** | Query a specific Tax ID; only locations/roles belonging to that Tax ID are returned. |
| **Multiple locations** | Primary, secondary, covering #1–3, and supplemental LOCATION# bundles grouped by Tax ID. |
| **Name/credential handling** | CAQH comb-above widget-hint name swaps (e.g. First=Arthur, Last=Vance, Middle=Pendelton). |
| **Degree/suffix validation** | Accepts only plausible credentials (MD, DO, PhD, etc.); rejects OCR noise. |
| **Low-confidence OCR notes** | Handwritten/poor-quality OCR values are surfaced with evidence, not forced. |
| **Form-type chooser** | UI shows available forms; user can select or use auto-detect. |
| **JSON API** | `/api/extract` multipart upload, `/api/health`, `/api/forms`. |

---

## Requirements

- Python 3.10+
- See `requirements.txt` for full dependency list.
- Tesseract OCR must be installed on the system (Windows installer or package manager).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Install Tesseract OCR on Windows:
#    Download from https://github.com/UB-Mannheim/tesseract/wiki
#    Or: choco install tesseract  /  scoop install tesseract

# 3. Start the server
cd forms\PROVIDER OCR TOOL
python server.py

# 4. Open http://127.0.0.1:5000 in your browser
#    - Upload a form PDF/DOCX/image
#    - Select form type (or Auto-detect)
#    - Enter optional Tax ID to filter
#    - View provider summary, locations by Tax ID, low-confidence notes
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Returns `{"status": "ok"}` |
| `/api/forms` | GET | Returns form-type chooser config |
| `/api/extract` | POST | Multipart form-data: `files` (PDF/DOCX/image), `formType` (optional), `taxId` (optional) |

**Response shape** (simplified):

```json
{
  "status": "success",
  "formType": { "key": "caqh_application", "label": "CAQH Provider Application", "confidence": 1, "requested": "auto" },
  "taxIdQuery": "74-1234567",
  "taxIdsFound": ["74-1234567"],
  "queryMatched": true,
  "availableTaxIds": ["74-1234567"],
  "taxProfiles": [
    {
      "taxId": "74-1234567",
      "roles": ["primary", "secondary"],
      "totalLocations": 2,
      "locations": [
        {
          "id": "loc_74-1234567_primary_0",
          "role": "primary",
          "street": "456 Magnolia Blossom Blvd",
          "suite": "200",
          "city": "Baton Rouge",
          "state": "LA",
          "zip": "70808",
          "phone": "(225) 555-0144",
          "groupNpis": ["1098765432"],
          "individualNpi": "1982736450",
          "taxId": "74-1234567",
          "taxIdRole": "primary",
          "pages": [1, 7, 8, 9, 10],
          "evidence": [{"field": "street", "confidence": 0.95}],
          "confidence": 0.92,
          "low_confidence": false,
          "notes": []
        }
      ],
      "confidence": 0.95
    }
  ],
  "provider": {
    "name": "Arthur Vance",
    "npi": "1982736450",
    "caqh_id": "15489320",
    "specialties": ["Family Medicine"],
    "board": { "name": "American Board of Family Medicine (ABFM)", "expiration": "01/02/2036" }
  },
  "lowConfidence": ["..."],
  "notes": ["..."]
}
```

---

## Supported Forms

### CAQH Provider Application
- 43 pages, native/widgets format.
- Comb-above name rows (values sit above captions).
- Widget hints for person names are trusted; name swapping via `above`/`widget_hint` reveals true identity.
- Primary practice location (pp. 7–10) + supplemental LOCATION# bundles (pp. 25–29).

### NH CAQH Provider Data Form
- 2-page OCR-only (no native text).
- High-confidence same-line OCR observations.
- Single Tax ID applies to all locations.
- Primary + secondary + covering locations #1–3.

### Illinois Standard Form
- 41 pages, handwritten.
- Poor OCR quality; all values reported as low-confidence with manual verification recommended.
- Section K primary site, p27 practitioner tax IDs, p29/L/m35 business arrangements.

### Louisiana Standardized Credentialing Application
- 10 pages.
- `PRIMARY/SECOND/THIRD/FOURTH PRACTICE LOCATION` blocks spanning 1–2 pages each.
- Each block: Physical Address, Billing Address, Correspondence Address, Medical Records Address, Office Hours table.
- Separate Home fields from practice locations; multiple Tax IDs per location block.

### Texas Standardized Credentialing Application
- 20 pages.
- Section I individual (p1), practice location (p6–7), Attachment F additional locations (p18–19).
- Tax ID + Group number/Name corresponding.
- Hours table (Mon–Sun), accessibility/languages sections.

### Generic / Auto-detect
- Label/proximity fallback across all pages.
- Works on DOCX, images, and any PDF with printed labels.

---

## Extraction Architecture

```
ingestion → lines/geometry → label-anchored field extraction → 
location/tax/business-arrangement segmentation → 
Tax ID filtering + confidence/source pages → provider summary
```

1. **Ingestion** (`ingest.py`): PDF text + form widgets + OCR (Tesseract psm 6 full-page, psm 11 ink-only). Native labels suppress OCR copies; coloured-ink overlay scans get a secondary psm 11 pass.

2. **Line segmentation** (`models.py`): Tokens clustered into visual lines by vertical overlap and centre-y.

3. **Label discovery** (`labels.py` + `fields.py`): Canonical label regexes find labels on each line; values read same-line/above/below/widget-hint.

4. **Profile extraction** (`profiles.py`): Each form type knows which fields to extract, from which pages/sections, how to segment locations/tax IDs/arrangements.

5. **Resolution** (`resolver.py`): Groups locations by Tax ID, filters by queried Tax ID, deduplicates, computes confidence/source/evidence, produces provider summary.

---

## Degree Allowlist (fields.py)

The `_clean_degree` function only accepts upper-case credential tokens from a curated list:

```
MD, DO, DPM, DC, DDS, DMD, PHD, PSYD, EDD, DNP, DSC, MSW, LCSW, LMSW, LICSW,
MFT, LMFT, LPC, LPCC, MS, MED, MSC, MPH, MBA, MHA, RN, BSN, MSN, APRN, NP,
FNP, AGNP, PMHNP, CNS, CRNA, CNM, PA, PAC, OD, AUD, DVM, PHARMD, RPH, JD
```

Lower-case OCR noise (e.g. `ing`, `caqh`, `note`, `arthur` as degree) is rejected.

---

## Low-Confidence OCR Handling

- Handwritten values are reported as low-confidence with raw OCR evidence.
- `_clean_specialty` rejects boilerplate (`accepting`, `existing`, `patients`, etc.).
- City/state/zip extraction on `above` values requires column bounds care (next-label cut).
- The UI surfaces all low-confidence notes so users can verify.

---

## UI

The front-end (`public/index.html`, `app.css`, `app.js`) connects to the Flask server at `127.0.0.1:5000`.

- Form-type chooser shows available forms.
- Multi-file upload (PDF, DOCX, images).
- Tax ID filter.
- Provider summary card.
- Tax-profile cards grouped by Tax ID with locations/roles.
- Source pages, confidence, low-confidence OCR notice.
- Export/search capabilities (basic).

---

## License

Internal use. See LICENSE for details.