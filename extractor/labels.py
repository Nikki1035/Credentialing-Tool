"""Label vocabulary shared by every form profile.

Patterns describe how a printed label can appear (including OCR spacing
variations).  They are used in two ways:

* ``extract_observations`` searches for a label and reads the value beside,
  below or above it.
* ``find_labels`` finds all labels on a line so a value is cut off before the
  next label starts (e.g. ``City: Baton Rouge State: LA County: Zip: 70808``).
"""
from __future__ import annotations

import re
from functools import lru_cache

_OPT = r"(?:\s*\*?\s*[:#])?"

FIELD_PATTERNS: dict[str, list[str]] = {
    # ------------------------------------------------------------------ names
    "last_name": [
        r"\bLast\s+Name\b(?:\s*\([^)]{0,25}\))?" + _OPT,
        r"\bApplicant(?:'s)?\s+Last\s+Name" + _OPT,
        r"\bProvider(?:'s)?\s+Last\s+Name" + _OPT,
        r"\bPhysician(?:'s)?\s+Last\s+Name" + _OPT,
        r"\bPractitioner(?:'s)?\s+Last\s+Name" + _OPT,
        r"\(\s*Last(?:\s+Name)?\s*\)",
        r"\bLastName\b",
        # Bare column-header captions ("Last  First  Middle  Suffix").  The
        # 2-word cap in _clean_name_value rejects left-aligned name RUNS
        # ("Maya R. Ellison MD") so the ordered-name-row fallback still
        # handles those layouts; aligned single surnames pass.
        r"\bLast\b(?=\s+(?:First|First\s+Name|MI|Middle)\b)",
    ],
    "first_name": [
        r"\bFirst\s+Name\b(?:\s*\([^)]{0,25}\))?" + _OPT,
        r"\bApplicant(?:'s)?\s+First\s+Name" + _OPT,
        r"\bProvider(?:'s)?\s+First\s+Name" + _OPT,
        r"\bPhysician(?:'s)?\s+First\s+Name" + _OPT,
        r"\bPractitioner(?:'s)?\s+First\s+Name" + _OPT,
        # Column caption style ("LAST NAME   FIRST   MIDDLE (JR., SR., ETC.)");
        # a trailing colon is allowed ("First:" on scanned applications), and
        # the colon form may be followed by another column caption on the
        # same joined line ("First: Middle:").
        r"\bFirst\b(?=\s+(?:MIDDLE|Middle\b|LAST|Last\b)"
        r"|\s*[:#]?\s*(?=(?:MIDDLE|Middle\b|LAST|Last\b)\b|$))",
        r"\(\s*First(?:\s+Name)?\s*\)",
        r"\bFirstName\b",
    ],
    "middle_name": [
        r"\bMiddle\s+(?:Name|Initial)\b(?:\s*\([^)]{0,30}\))?" + _OPT,
        r"\bM\.\s*I\.?" + _OPT,
        # Column caption style ("LAST NAME   FIRST   MIDDLE (JR., SR., ETC.)");
        # a trailing colon is allowed ("Middle:" on scanned applications), the
        # colon form may be followed by the "Last" caption ("Middle: Last:"),
        # and bare column headers ("Last  First  Middle  Suffix") match too.
        r"\bMiddle\b(?=\s*[:#]?\s*(?:\(|Name|Initial)"
        r"|\s*[:#]?\s*(?=(?:LAST|Last\b|SUFFIX|Suffix\b|FIRST|First\b)\b|$))",
        r"\(\s*(?:Middle(?:\s+Name)?|MI)\s*\)",
        r"\bMiddleName\b",
    ],
    "other_last_name": [
        r"\bOther\s+Last\s+Name\b\s*\*?",
    ],
    "other_first_name": [
        r"\bOther\s+First\s+Name\b\s*\*?",
    ],
    "other_middle_name": [
        r"\bOther\s+Middle\s+Name\b\s*\*?",
    ],
    "other_name": [
        r"\bOther\s+Last\s+Name" + _OPT,
        r"\bOther\s+First\s+Name" + _OPT,
        r"\bOther\s+Middle\s+Name" + _OPT,
        r"\bAny\s+other\s+name\s+under\s+which\s+you\s+have\s+been\s+known\b[^:]{0,20}(?:\(AKA\))?\s*[:#]?",
        r"\bAny\s+other\s+name[^:]{0,50}(?:\(AKA\)|[:#])",
        r"\bList\s+other\s+names?[^:]{0,50}?\s*[:#]?",
        r"\bAKA\b" + _OPT,
        r"\bFormer(?:ly)?\s+Name" + _OPT,
        r"\bOther\s+Names?\s+Used" + _OPT,
        r"\bOther\s+Name\s+(?:Used|by\s+Which\s+You\s+Have\s+Been\s+Known)",
        r"\bAny\s+other\s+name\s+under\s+which\s+you\s+have\s+been\s+known\b[^:]{0,20}",
    ],
    "degree": [
        r"\bProfessional\s+Degree(?:\(?s\)?)?" + _OPT,
        r"\bDegrees?\b" + _OPT,
        r"\bProvider\s+Type(?:\s*\([^)]{0,60}\))?" + _OPT,
        # Trailing \b: the running header "Uniform Credentialing Application"
        # on every page must NOT match as a degree caption.
        r"\bCredentials?\b" + _OPT,
    ],
    "suffix": [
        r"\bSuffix\b(?:\s*\([^)]{0,40}\))?" + _OPT,
    ],

    # -------------------------------------------------------------------- IDs
    "individual_npi": [
        r"\bIndividual\s+NPI" + _OPT,
        r"\bNPI\s+Individual\b" + _OPT,
        r"\bNPI\s*[-\u2013]\s*Individual" + _OPT,
        r"\bIndividual\s+National\s+Provider\s+Identifier(?:\s+Number)?" + _OPT,
        r"\bNational\s+Provider\s+Identification(?:\s+Number)?(?:\s*\(NPI\))?" + _OPT,
        r"\bNational\s+Provider\s+Identifier(?:\s+Number)?" + _OPT,
        r"\bNPI\s*[:#]",
    ],
    "group_npi": [
        r"\bGroup\s*NPI(?:\(s\)|s)?" + _OPT,
        r"\bGroup\s+National\s+Provider\s+Identifier(?:\s+Number)?" + _OPT,
        r"\bNPI\s+Group\b" + _OPT,
        r"\bNPI\s*[-\u2013]\s*Group" + _OPT,
        r"\bNPI\s*\(\s*Group\s*\)" + _OPT,
        r"\bEntity\s+type\s*2\s*\(group\)\s*NPI(?:\s+number)?" + _OPT,
    ],
    "caqh_id": [
        r"\bCAQH\s+(?:Provider\s+)?(?:ID|Number|No\.?|#)" + _OPT,
    ],
    "medicare_id": [
        r"\bMedicare\s+(?:Provider\s+)?(?:ID|Number|No\.?|#)" + _OPT,
        r"\bMedicare\s+ID\b" + _OPT,
        r"\bMedicare\s*[:#]",
        r"\bMedicare\s+Number" + _OPT,
    ],
    "medicaid_id": [
        r"\bMedicaid\s+(?:Provider\s+)?(?:ID|Number|No\.?|#)" + _OPT,
        r"\bMedicaid\s+ID\b" + _OPT,
        r"\bMedicaid\s+Number" + _OPT,
        r"\bMedicaid\s*[:#]",
    ],
    "license_number": [
        r"\b(?:Illinois\s+)?Professional\s+License\s+(?:Number|No\.?|#)" + _OPT,
        r"\bState\s+License\s+(?:Number|No\.?|#)" + _OPT,
        r"\bState\s*/\s*License\s+(?:Number|No\.?|#)" + _OPT,
        r"\bLicense\s*/\s*State\b" + _OPT,
        r"\bPractitioner'?s?\s+License\s+(?:Number|No\.?|#)" + _OPT,
        r"\bOregon\s+license\s+or\s+registration\s+number" + _OPT,
        r"\bLicense\s+(?:Number|No\.?|#)" + _OPT,
        r"\bLicense\s*#" + _OPT,
    ],
    "license_state": [
        r"\bLicense\s+(?:Issuing\s+)?State" + _OPT,
        r"\bState\s+of\s+Licensure" + _OPT,
    ],
    "license_status_code": [
        r"\bLicense\s+Status\s+Code" + _OPT,
    ],
    "license_type": [
        r"\bLicense\s+Type" + _OPT,
    ],
    "license_issue_date": [
        r"\bLicense\s+Issue\s+Date" + _OPT,
    ],
    "license_expiration_date": [
        r"\bLicense\s+Expiration\s+Date" + _OPT,
        r"\bExpiration\s+Date\b" + _OPT,
    ],
    "dea_state": [
        r"\bDEA\s+State\s+of\s+Registration" + _OPT,
    ],
    "dea_issue_date": [
        r"\bDEA\s+Issue\s+Date" + _OPT,
    ],
    "dea_expiration_date": [
        r"\bDEA\s+Expiration\s+Date" + _OPT,
    ],
    "medicaid_state": [
        r"\bMedicaid\s+State" + _OPT,
    ],
    "upin": [
        r"\bUPIN(?:\s+Number)?" + _OPT,
    ],
    "dea_number": [
        r"\b(?:Federal\s+)?DEA\s+(?:(?:License|Registration|Reg\.?)\s+)?"
        r"(?:Number|No\.?|#)" + _OPT,
        r"\bDEA\s+License\s+Number" + _OPT,
        r"\bDEA\s+Registration\s+(?:Number|No\.?|#)" + _OPT,
    ],
    "ssn": [
        r"\bSocial\s+Security(?:\s+(?:Number|No\.?|#))?" + _OPT,
        r"\bSSN\b" + _OPT,
    ],
    "dob": [
        r"\bDate\s+of\s+Birth" + _OPT,
        r"\bBirth\s+Date" + _OPT,
        r"\bBirthday(?:\s+Date)?" + _OPT,
        r"\bDOB\b" + _OPT,
    ],
    "gender": [
        r"\bGender\b" + _OPT,
        r"\bSex\b" + _OPT,
    ],

    # -------------------------------------------------------------------- tax
    "primary_tax_id": [
        r"\bPrimary\s+Tax\s+ID(?:\s*\(\s*One\s+Only\s*\))?\s*\*?" + _OPT,
    ],
    "individual_tax_id": [
        r"\bIndividual\s+Tax\s+ID(?:\s+Number)?" + _OPT,
        r"\bUse\s+Individual\s+Tax\s+ID" + _OPT,
    ],
    "group_tax_id": [
        r"\bGroup\s+Tax\s+ID(?:\s+Number)?" + _OPT,
        r"\bUse\s+Group\s+Tax\s+ID" + _OPT,
    ],
    "tax_id": [
        r"\bTax\s+ID\s+for\s+this\s+Arrangement" + _OPT,
        r"\bTax\s+ID\s+Numbers?\s+used" + _OPT,
        r"\bTax\s+ID\s+Number\s+and\s+Associated[^:]{0,60}",
        r"\bIRS\s+Tax\s+ID(?:\s+Number)?" + _OPT,
        r"\bTax\s+ID\s+Number" + _OPT,
        r"\bTax\s+ID\s*(?:No\.?|#)" + _OPT,
        r"\bTax\s+Identification\s+Number" + _OPT,
        r"\bTaxpayer\s+Identification\s+Number" + _OPT,
        r"\bFederal\s+Tax\s+ID(?:\s+Number)?" + _OPT,
        r"\bTIN\b" + _OPT,
        r"\bEIN\b" + _OPT,
        r"\bTax\s+ID\b" + _OPT,
    ],
    "tax_id_other": [
        r"\bTax\s+ID\s*#" + _OPT,
        r"\bAdditional\s+Tax\s+ID" + _OPT,
        r"\bOther\s+Tax\s+ID" + _OPT,
    ],
    # --------------------------------------------------------------- practice
    "practice_name": [
        r"\bPhysician\s+Group\s*/\s*Practice\s+Name(?:\s*\(?\s*To\s+Appear\s+In\s+(?:The\s+)?Directory\s*\)?)?"
        r"(?:\s*\(\s*Do\s+Not\s+Abbreviate\s*\))?\s*\*?\s*[:#]?",
        r"\bGroup\s+Name\s*/\s*Practice\s+Name(?:\s*\(?\s*To\s+Appear\s+In\s+(?:The\s+)?Directory\s*\)?)?\s*[:#]?",
        r"\b(?:Primary\s+)?Site\s+Group\s*/\s*Business\s+Name" + _OPT,
        r"\bGroup\s*/\s*Business\s+Name(?:\s+As\s+It\s+Appears[^:]{0,30})?\s*[:#]?",
        r"\bPrimary\s+Practice\s+Name" + _OPT,
        r"\bName\s+of\s+primary\s+practice[^:]{0,40}",
        r"\bName\s+of\s+Practice\b" + _OPT,
        r"\bPractice\s+Name" + _OPT,
        r"\bGroupBusiness\s+Name" + _OPT,
        r"\bGroup\s+Name\b(?!\s+Corresponding)" + _OPT,
        r"\bInstitution\s*/?\s*Group\s*/?\s*Clinic\s+Name(?:\s*\([^)]{0,30}\))?" + _OPT,
        r"\bClinic\s+Name" + _OPT,
    ],
    "group_corporate_name": [
        r"\bGroup\s*/?\s*Corporate\s+Name(?:\s+As\s+It\s+Appears\s+On\s+(?:IRS\s+)?W-?9)?(?:\s*,?\s*If\s+Different\s+From\s+Above)?(?:\s*\(\s*Do\s+Not\s+Abbreviate\s*\))?\s*[:#]?",
        r"\bGroup\s*/\s*Corporate\s+Name\s+As\s+It\s+Appears\s+On\s+W-?9[^:]{0,45}",
        r"\bName\s+to\s+which\s+Employer\s+Identification\s+Number[^:]{0,100}",
        r"\bName\s+to\s+which\s+Employer\s+Identification\s+Number\s*\(EIN\)\s+is\s+registered(?:\s+with\s+the\s+IRS)?(?:\s*\([^)]{0,90}\))?\s*[:#]?",
    ],
    "group_name_tax": [
        r"\bGroup\s+Name\s+Corresponding\s+to\s+Tax\s+ID\s+Number" + _OPT,
        r"\bName\s+Affiliated\s+with\s+Tax\s+ID\s+Number" + _OPT,
    ],
    "group_number": [
        r"\bGroup\s+Number\s+Corresponding\s+to\s+Tax\s+ID\s+Number" + _OPT,
    ],
    "taxonomy": [
        r"\bPractitioner'?s?\s+Taxonomy(?:\s+Code)?" + _OPT,
        r"\bTaxonomy\s+Code" + _OPT,
        r"\bTaxonomy" + _OPT,
    ],
    "primary_specialty": [
        r"\bPrimary\s+Specialty(?:\s*\([^)]{0,50}\))?" + _OPT,
        r"\bPrincipal\s+[Cc]linical\s+[Ss]pecialty" + _OPT,
    ],
    "secondary_specialty": [
        r"\bSecondary\s+Specialty(?:\s*\([^)]{0,50}\))?" + _OPT,
        r"\bAdditional\s+clinical\s+practice\s+specialt(?:y|ies)" + _OPT,
    ],
    "specialty": [
        r"\bSpecialty\s*/\s*Subspecialty(?:\s*\(?[IVX]+\)?)?" + _OPT,
        r"\bSpecialty\s+(?:I|II|III|IV|V)\b" + _OPT,
        r"\bSpecialty\s+practiced\s+at\s+this\s+(?:site|location)" + _OPT,
        r"\bClinical\s+Specialty" + _OPT,
        r"\b(?:Areas?\s+of\s+)?Clinical\s+Expertise" + _OPT,
        # Not "specialty(ies)." inside an instruction sentence, and not the
        # "Single/Multi-Specialty Group" practice-type checkbox options.  No
        # trailing \b: widget field names like "Specialty1.11.0.0" rely on
        # the prefix.
        r"\bSpecialty(?!\(?ies)(?!\s*Group\b)" + _OPT,
    ],
    "board_name": [
        r"\b(?:Primary|Secondary)\s+Specialty\s+Board" + _OPT,
        r"\bIf\s+[Yy]es,?\s*(?:name\s+of\s+)?board\s+name" + _OPT,
        r"\bName\s+of\s+(?:the\s+)?Certifying\s+Board" + _OPT,
        r"\bName\s+of\s+Issuing\s+Board" + _OPT,
        r"\bBoard\s+Specialty" + _OPT,
        r"\bCertifying\s+Board(?:\s+Name)?" + _OPT,
        r"\bBoard\s+Name" + _OPT,
    ],
    "board_expiration_date": [
        r"\bIf\s+[Yy]es,?\s*expiration\s+date" + _OPT,
        r"\bBoard\s+Certification\s+Expiration\s+Date" + _OPT,
        r"\bExpiration\s+Date\s+of\s+(?:Board\s+)?Certification" + _OPT,
        r"\bExpiration\s+Date" + _OPT,
        r"\bBoard\s+Expiration(?:\s+Date)?" + _OPT,
    ],
    "website": [
        r"\bOffice\s+Website" + _OPT,
        r"\bWebsite" + _OPT,
    ],
    "billing_company": [
        r"\bBilling\s+Company'?s?\s+Name(?:\s*\([^)]{0,30}\))?" + _OPT,
    ],
    "department_name": [
        r"\bDepartment\s+Name(?:\s+If\s+Hospital[-\s]?based)?" + _OPT,
    ],
    "check_payable_to": [
        r"\bCheck\s+Payable\s+To\b" + _OPT,
    ],
    "building_name": [
        r"\bBuilding\s+Name" + _OPT,
    ],

    # --------------------------------------------------------------- location
    "street_number": [
        r"\bNUMBER\s*\*?(?=\s+(?:STREET|Street|Suite|SUITE|APT|Apt|Building|BUILDING)\b)",
        r"\bNUMBER\s*\*?\s*$",
    ],
    "street": [
        r"\bHome\s+Street\s+Address" + _OPT,
        r"\bHome\s+Mailing\s+Address" + _OPT,
        r"\b(?:Primary|Secondary)\s+Office\s+(?:Street\s+|Mailing\s+)?Address" + _OPT,
        r"\bCovering\s+Location\s*#?\s*\d+\s*\*?\s+Street\s+Address" + _OPT,
        r"\b(?:Primary|Secondary)\s+Clinical\s+Practice\s+(?:street\s+)?address" + _OPT,
        r"\bPractice\s+Location\s+Address(?:\s+Primary)?" + _OPT,
        r"\bPhysical\s+Address" + _OPT,
        r"\bOffice\s+Mailing\s+Address" + _OPT,
        r"\bOffice\s+Street\s+Address" + _OPT,
        r"\b(?:Additional|Other)\s+Office\s+Address" + _OPT,
        r"\bOffice\s+Address(?:\s*[-\u2013]\s*Number\s+and\s+Street(?:\s*[-\u2013]\s*Suite)?)?" + _OPT,
        r"\bPractice\s+Address" + _OPT,
        r"\bClinic\s+Address" + _OPT,
        r"\bSite\s+Address" + _OPT,
        r"\bStreet\s+Address" + _OPT,
        r"\bAddress\s+Line\s*1" + _OPT,
        r"\bAddress\b(?=\s*[:#])",
        r"\bSTREET\s*\*?(?=\s|$)",
    ],
    "suite": [
        r"\bSuite\s*/\s*(?:Apt\.?|Building)" + _OPT,
        r"\bSuite\s*(?:Number|No\.?|#|Apt\.?)?" + _OPT,
        r"\bSUITE\s*/\s*BUILDING" + _OPT,
        r"\bApt\.?\s*(?:Number|No\.?|#)?" + _OPT,
    ],
    "city": [
        r"\b(?:Primary|Secondary)\s+Office\s+City" + _OPT,
        r"\bCovering\s+Location\s*#?\s*\d+\s+City" + _OPT,
        r"\bCity\s+of\s+Birth" + _OPT,
        r"\bOffice\s+City" + _OPT,
        # St\b (not St\.?) — "St.?" swallowed the "St" of "State", killing
        # every "City State" caption pair.
        r"\bCity\b(?!\s+(?:Street|St\b|Road|Rd|Ave|Avenue))" + _OPT,
    ],
    "county": [
        r"\bCounty\b" + _OPT,
    ],
    "state": [
        r"\bState\s*/\s*Country" + _OPT,
        r"\bState\s+of\s+Birth" + _OPT,
        r"\bOffice\s+State" + _OPT,
        r"\bState\b(?!\s+(?:Street|St\b|Ave|Avenue|Road|Rd|Blvd|Boulevard|License|Board|Farm|Insurance|Law|ID|Id|Identification))" + _OPT,
    ],
    "country": [
        r"\bCountry\s+of\s+Birth" + _OPT,
        r"\bCountry\s+of\s+Issue" + _OPT,
        r"\bCOUNTRY\s+CODE" + _OPT,
        # NOTE: a bare \bCountry\b pattern was removed — it matched the word
        # "Country" inside practice names like "Hill Country Orthopedic".
    ],
    "zip": [
        r"\bZip\s*Code" + _OPT,
        r"\bZip\b" + _OPT,
        r"\bPostal\s+Code" + _OPT,
    ],
    "mailing_address": [
        r"\bHome\s+Mailing\s+Address" + _OPT,
    ],
    "correspondence_address": [
        r"\bCorrespondence\s+Address(?:\s*\([^)]{0,70}\))?" + _OPT,
        r"\b(?:Other|Correspondence)\s+Office\s+Street\s+Address" + _OPT,
    ],
    "medical_records_address": [
        r"\bMedical\s+Records?\s+Address(?:\s*\([^)]{0,80}\))?" + _OPT,
    ],
    "office_manager": [
        r"\bOffice\s+Administrator" + _OPT,
        r"\bOffice\s+Manager" + _OPT,
    ],

    # ---------------------------------------------------------------- contact
    "phone": [
        r"\b(?:Primary|Secondary)\s+Telephone(?:\s+Number)?" + _OPT,
        r"\bCovering\s+Location\s*#?\s*\d+\s+Telephone" + _OPT,
        r"\bTelephone\s+Number\s*,\s*if\s+Different\s+from\s+Primary\s+Site" + _OPT,
        r"\bMain\s+(?:Telephone|Phone)\s+Number" + _OPT,
        r"\bMain\s+(?:Telephone|Phone)" + _OPT,
        r"\bAppointment\s+(?:Phone|Telephone)\s+Number" + _OPT,
        r"\bPatient\s+[Aa]ppointment\s+[Tt]elephone\s+[Nn]umber" + _OPT,
        r"\b(?:Primary\s+)?Office\s+Telephone(?:\s+(?:Number|No\.?))?" + _OPT,
        r"\bOffice\s+Phone(?:\s+(?:Number|No\.?))?" + _OPT,
        r"\bPractice\s+Phone(?:\s+Number)?" + _OPT,
        r"\bPrimary\s+Phone(?:\s+Number)?" + _OPT,
        r"\bDaytime\s+Phone(?:\s+Number)?" + _OPT,
        r"\bMobile(?:\s+Phone)?(?:\s+Number)?" + _OPT,
        r"\bCell\s+Phone(?:\s+Number)?" + _OPT,
        r"\bOffice\s+Manager'?s?\s+Telephone\s+Number" + _OPT,
        r"\bPhone\s+Number" + _OPT,
        r"\bTelephone\s+Number" + _OPT,
        r"\bTelephone\b" + _OPT,
        r"\bPhone\b" + _OPT,
    ],
    "fax": [
        r"\b(?:Primary|Secondary)\s+(?:Office\s+)?Fax(?:\s+(?:Number|No\.?))?" + _OPT,
        r"\bCovering\s+Location\s*#?\s*\d+\s+Fax" + _OPT,
        r"\bFax\s+Number" + _OPT,
        r"\bFax\b" + _OPT,
    ],
    "back_office_phone": [
        r"\bBack\s+Office\s+Phone(?:\s+Number)?" + _OPT,
        r"\bBack\s+Office\s+Telephone(?:\s+Number)?" + _OPT,
    ],
    "email": [
        r"\bOffice\s+E-?\s?mail(?:\s+Address)?" + _OPT,
        r"\bBilling\s+E-?\s?mail(?:\s+Address)?" + _OPT,
        r"\bCorrespondence\s+E-?\s?mail(?:\s+Address)?" + _OPT,
        r"\bMedical\s+Records?\s+E-?\s?mail(?:\s+Address)?" + _OPT,
        r"\bE-?\s?mail\s+Address" + _OPT,
        r"\bE-?\s?mail\b" + _OPT,
    ],
    "hours": [
        r"\bOffice\s+Hours" + _OPT,
        r"\bHours\s+of\s+Operation" + _OPT,
        r"\bBusiness\s+Hours" + _OPT,
        r"\bHours\s+patients\s+are\s+seen" + _OPT,
        r"\bPlease\s+provide\s+the\s+business\s+hours[^:]{0,100}:?",
        r"\bHOURS\s+PATIENTS\s+ARE\s+SEEN" + _OPT,
    ],
    "site_specific_medicaid": [
        r"\bSite\s*-?\s*Specific\s+Medicaid(?:\s+Number)?" + _OPT,
        r"\bMedicaid\s+Number\s+at\s+Site" + _OPT,
    ],
    "accepting_new_patients": [
        r"\b(?:currently\s+)?(?:accepting|accept)\s+(?:new\s+)?patients\b",
        r"\bAccepting\s+Patients\b",
    ],
    "handicap_accessible": [
        r"\bHandicap(?:ped)?\s+Access(?:ible)?" + _OPT,
        r"\bWheelchair\s+Accessible" + _OPT,
        r"\bADA\s+Accessible" + _OPT,
        r"\bAccessible\s+to\s+Disabled" + _OPT,
        r"\bDisability\s+Access" + _OPT,
    ],
    "accessibility_features": [
        r"\bAccessibility\s+Features?" + _OPT,
        r"\bHandicap\s+Features?" + _OPT,
        r"\bAccessible\s+Features?" + _OPT,
        r"\bADA\s+Features?" + _OPT,
    ],
    "parking_accessible": [
        r"\bAccessible\s+Parking" + _OPT,
        r"\bHandicap\s+Parking" + _OPT,
        r"\bDisabled\s+Parking" + _OPT,
        r"\bParking\s+for\s+Disabled" + _OPT,
    ],
    "entrance_accessible": [
        r"\bAccessible\s+Entrance" + _OPT,
        r"\bHandicap\s+Entrance" + _OPT,
        r"\bMain\s+Entrance\s+Accessible" + _OPT,
    ],
    "restroom_accessible": [
        r"\bAccessible\s+Restroom" + _OPT,
        r"\bHandicap\s+Restroom" + _OPT,
        r"\bDisabled\s+Restroom" + _OPT,
    ],
    "exam_room_accessible": [
        r"\bAccessible\s+Exam\s+Room" + _OPT,
        r"\bHandicap\s+Exam\s+Room" + _OPT,
    ],
    "elevator_accessible": [
        r"\bElevator\s+Access" + _OPT,
        r"\bAccessible\s+Elevator" + _OPT,
    ],
    "ramp_accessible": [
        r"\bRamp\s+Access" + _OPT,
        r"\bWheelchair\s+Ramp" + _OPT,
        r"\bAccessible\s+Ramp" + _OPT,
    ],
    "telemedicine": [
        r"\bTelemedicine" + _OPT,
        r"\bTelehealth" + _OPT,
        r"\bVirtual\s+Care" + _OPT,
        r"\bRemote\s+Patient\s+Monitoring" + _OPT,
        r"\bE-Visit" + _OPT,
    ],
    "teledentistry": [
        r"\bTeledentistry" + _OPT,
        r"\bVirtual\s+Dental" + _OPT,
        r"\bRemote\s+Dental" + _OPT,
    ],

    # ----------------------------------------------------------- linking keys
    "location_number": [
        r"\bLocation\s*\*?\s*#\s*\*?" + _OPT,
        r"\bLocation\s+Number" + _OPT,
    ],
    "site_number": [
        r"\bSite\s*#\s*\*?" + _OPT,
    ],
    "arrangement_name": [
        r"\bName\s+of\s+Business\s+Arrangement(?:\s+on\s+SS-?4\s+or\s+W-?9\s+Form)?" + _OPT,
    ],
    "group_number_corresponding": [
        r"\bGroup\s+Number\s+Corresponding\s+to\s+Tax\s+ID\s+Number" + _OPT,
    ],
    "arrangement_type": [
        r"\bType\s+of\s+Arrangement(?:\s*\([^)]{0,90}\))?" + _OPT,
    ],
    "billing_address": [
        r"\bBilling\s+Address\s*\([^)]{0,70}\)" + _OPT,
        r"\bBilling\s+Address(?:\s*,?\s*if\s+Different\s+from\s+(?:the\s+)?(?:Primary\s+)?Site)?" + _OPT,
        r"\bBilling\s+Address\s+on\s+W-?9" + _OPT,
        r"\bBilling\s+Address\s+on\s+W9" + _OPT,
        r"\bW-?9\s+Billing\s+Address" + _OPT,
    ],
    "billing_address_line2": [
        r"\bBilling\s+Address\s+Line\s+2" + _OPT,
        r"\bBilling\s+Address\s+2" + _OPT,
    ],
    "billing_city": [
        r"\bBilling\s+City" + _OPT,
    ],
    "billing_state": [
        r"\bBilling\s+State" + _OPT,
    ],
    "billing_zip": [
        r"\bBilling\s+Zip" + _OPT,
        r"\bBilling\s+Postal\s+Code" + _OPT,
    ],
    "billing_country": [
        r"\bBilling\s+Country" + _OPT,
    ],
    "billing_phone": [
        r"\bTelephone\s+Number\s*,?\s*if\s+Different\s+from\s+(?:Primary\s+)?Site" + _OPT,
        r"\bBilling\s+Phone" + _OPT,
    ],
    "billing_fax": [
        r"\bBilling\s+Fax(?:\s+(?:Number|No\.?|#))?" + _OPT,
    ],
    "billing_contact": [
        r"\bBilling\s+Representative" + _OPT,
        r"\bContact\s+Person" + _OPT,
        r"\bBilling\s+Contact" + _OPT,
    ],
    "billing_email": [
        r"\bBilling\s+E-?\s?mail" + _OPT,
        r"\bBilling\s+Email" + _OPT,
    ],
    "billing_contact_title": [
        r"\bBilling\s+Contact\s+Title" + _OPT,
    ],
    "w9_billing_address": [
        r"\bW-?9\s+Billing\s+Address" + _OPT,
        r"\bBilling\s+Address\s+on\s+W-?9" + _OPT,
    ],
    "w9_name": [
        r"\bName\s+on\s+W-?9" + _OPT,
        r"\bName\s+as\s+it\s+Appears\s+on\s+W-?9" + _OPT,
    ],

    # ------------------------------------------------------------- person name
    "person_name": [
        r"\bProvider\s+Name" + _OPT,
        r"\bPractitioner\s+Name" + _OPT,
        r"\bPhysician\s+Name" + _OPT,
        r"\bApplicant\s+Name" + _OPT,
        r"\bName\s+of\s+Applicant" + _OPT,
        r"\bMember\s+Name" + _OPT,
        r"\bName\s*[:#]?\s*$",
    ],
}


def compile_patterns(patterns: list[str]) -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


@lru_cache(maxsize=None)
def field_regex(field: str) -> re.Pattern:
    """One alternation for a canonical field's label patterns."""
    pats = FIELD_PATTERNS.get(field, [])
    if not pats:
        return re.compile(r"(?!x)x")
    return re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)


@lru_cache(maxsize=None)
def boundary_regex(extra: tuple[str, ...] = ()) -> re.Pattern:
    """Alternation of *all* labels, used to cut a line at the next label."""
    pats: list[str] = []
    for key, values in FIELD_PATTERNS.items():
        if key in {"other_name"}:
            continue
        pats.extend(values)
    pats.extend(extra)
    seen: set[str] = set()
    unique: list[str] = []
    for p in pats:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return re.compile("|".join(f"(?:{p})" for p in unique), re.IGNORECASE)


def get_patterns(field: str) -> list[str]:
    return FIELD_PATTERNS.get(field, [])


def field_name_patterns() -> list[tuple[str, re.Pattern]]:
    return [(k, field_regex(k)) for k in FIELD_PATTERNS]
