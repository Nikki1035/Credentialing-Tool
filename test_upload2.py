import sys, os, io
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from server import app

nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'

with app.test_client() as client:
    with open(nh_pdf, 'rb') as f:
        data = f.read()
    
    # Test with taxId query
    response = client.post('/api/extract',
        data={'files': (io.BytesIO(data), 'CAQH filled.pdf'), 'taxId': '74-1234567'},
        content_type='multipart/form-data')
    print('Status:', response.status_code)
    result = response.get_json()
    print('Provider name:', result.get('provider', {}).get('name'))
    print('Tax ID query:', result.get('taxIdQuery'))
    print('Query matched:', result.get('queryMatched'))
    print('Form type:', result.get('formType'))
    print('Profiles:', len(result.get('taxProfiles', [])))
    if result.get('taxProfiles'):
        for tp in result['taxProfiles']:
            print('  Tax ID:', tp.get('taxId'), 'roles:', tp.get('roles'), 'locations:', tp.get('totalLocations'))
