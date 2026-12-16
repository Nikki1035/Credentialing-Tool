import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.fields import extract_observations
from extractor.ingest import extract_pdf_pages

caqh_pdf = r'F:\Projects\provider tool\Forms\caqh-provider-application half filled.pdf'

doc = extract_pdf_pages(open(caqh_pdf, 'rb').read(), caqh_pdf)
observations = extract_observations(doc)

for obs in observations:
    if obs.field in ('tax_id', 'primary_tax_id', 'individual_tax_id', 'group_tax_id', 'tax_id_other'):
        print(f'  {obs.field}: {obs.value} (conf={obs.confidence:.2f}, method={obs.method}, page={obs.page}, label={obs.label_text[:40]!r})')
