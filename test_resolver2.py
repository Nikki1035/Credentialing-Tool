import sys, os, io, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.resolver import resolve_provider
from extractor.ingest import extract_pdf_pages

nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'

doc = extract_pdf_pages(open(nh_pdf, 'rb').read(), nh_pdf)
result = resolve_provider(doc, tax_id_query='74-1234567')
print('tax_ids_found:', result.get('tax_ids_found'))
print('query_matched:', result.get('query_matched'))
print('tax_id_query:', '74-1234567')
print('in check:', '74-1234567' in result.get('tax_ids_found', []))

# Check exact string match
for tid in result.get('tax_ids_found', []):
    print(f'  Found: "{tid}" (repr: {repr(tid)})')
    print(f'  Query: "74-1234567" (repr: {repr("74-1234567")})')
    print(f'  Equal: {tid == "74-1234567"}')
