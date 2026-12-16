import sys, os, io
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from server import app

caqh_pdf = r'F:\Projects\provider tool\Forms\caqh-provider-application half filled.pdf'

with app.test_client() as client:
    with open(caqh_pdf, 'rb') as f:
        data = f.read()
    
    response = client.post('/api/extract',
        data={'files': (io.BytesIO(data), 'caqh-provider-application half filled.pdf'), 'formType': 'caqh_application'},
        content_type='multipart/form-data')
    print('Status:', response.status_code)
    result = response.get_json()
    print('Provider name:', result.get('provider', {}).get('name'))
    print('First name:', result.get('provider', {}).get('first_name'))
    print('Last name:', result.get('provider', {}).get('last_name'))
    print('Middle name:', result.get('provider', {}).get('middle_name'))
    print('Other first:', result.get('provider', {}).get('other_first_name'))
    print('Other last:', result.get('provider', {}).get('other_last_name'))
    print('Other middle:', result.get('provider', {}).get('other_middle_name'))
    print('Individual NPI:', result.get('provider', {}).get('individual_npi'))
    print('Form type:', result.get('formType'))
    print('Profiles:', len(result.get('taxProfiles', [])))
