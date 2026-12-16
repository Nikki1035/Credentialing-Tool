import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.resolver import resolve_provider
from extractor.ingest import extract_pdf_pages

caqh_pdf = r'F:\Projects\provider tool\Forms\caqh-provider-application half filled.pdf'

doc = extract_pdf_pages(open(caqh_pdf, 'rb').read(), caqh_pdf)
result = resolve_provider(doc)
print('Resolver result:')
print('  status:', result.get('status'))
print('  tax_ids_found:', result.get('tax_ids_found'))
print('  query_matched:', result.get('query_matched'))
print('  available_tax_ids:', result.get('available_tax_ids'))
print('  locations:', len(result.get('locations', [])))
if result.get('locations'):
    for loc in result['locations']:
        print('  ', loc.get('role'), loc.get('tax_id'), loc.get('city'))
print('  provider:', result.get('provider'))
