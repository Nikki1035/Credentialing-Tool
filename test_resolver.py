import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.resolver import resolve_provider
from extractor.ingest import extract_pdf_pages

nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'

# Test resolver directly
doc = extract_pdf_pages(open(nh_pdf, 'rb').read(), nh_pdf)
result = resolve_provider(doc, tax_id_query='74-1234567')
print('Resolver result:')
print('  status:', result.get('status'))
print('  tax_ids_found:', result.get('tax_ids_found'))
print('  query_matched:', result.get('query_matched'))
print('  available_tax_ids:', result.get('available_tax_ids'))
print('  locations:', len(result.get('locations', [])))
if result.get('locations'):
    for loc in result['locations']:
        print('  ', loc.get('role'), loc.get('tax_id'), loc.get('city'))
