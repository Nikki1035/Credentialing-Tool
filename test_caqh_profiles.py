import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.profiles import extract_provider_data, detect_form_type
from extractor.ingest import extract_pdf_pages

caqh_pdf = r'F:\Projects\provider tool\Forms\caqh-provider-application half filled.pdf'

doc = extract_pdf_pages(open(caqh_pdf, 'rb').read(), caqh_pdf)
result = extract_provider_data(doc, form_type='caqh_application')
print('Profiles result:')
print('  first_name:', result.get('first_name'))
print('  last_name:', result.get('last_name'))
print('  middle_name:', result.get('middle_name'))
print('  other_first_name:', result.get('other_first_name'))
print('  other_last_name:', result.get('other_last_name'))
print('  other_middle_name:', result.get('other_middle_name'))
print('  individual_npi:', result.get('individual_npi'))
print('  tax_id:', result.get('tax_id'))
print('  group_npi:', result.get('group_npi'))
