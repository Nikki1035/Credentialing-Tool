import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.resolver import _extract_tax_ids_from_observations
from extractor.fields import extract_observations
from extractor.ingest import extract_pdf_pages

nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'

doc = extract_pdf_pages(open(nh_pdf, 'rb').read(), nh_pdf)
observations = extract_observations(doc)

tax_ids = _extract_tax_ids_from_observations(observations)
print('Tax IDs extracted:', tax_ids)

# Also check all tax-related observations
for obs in observations:
    if obs.field in ('tax_id', 'primary_tax_id', 'individual_tax_id', 'group_tax_id'):
        print(f'  {obs.field}: {obs.value} (conf={obs.confidence:.2f}, method={obs.method})')
