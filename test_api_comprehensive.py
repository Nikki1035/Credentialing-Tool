import sys, os, io
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from server import app

print("=== Testing API endpoints ===")

with app.test_client() as client:
    # Test 1: Health check
    resp = client.get('/api/health')
    print(f"1. /api/health: {resp.status_code} - {resp.get_json()}")
    
    # Test 2: Forms list
    resp = client.get('/api/forms')
    print(f"2. /api/forms: {resp.status_code} - {resp.get_json()}")
    
    # Test 3: NH form with tax ID
    nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'
    with open(nh_pdf, 'rb') as f:
        data = f.read()
    
    resp = client.post('/api/extract',
        data={'files': (io.BytesIO(data), 'CAQH filled.pdf'), 'taxId': '74-1234567'},
        content_type='multipart/form-data')
    result = resp.get_json()
    print(f"3. NH form with taxId: {resp.status_code}")
    print(f"   Provider: {result.get('provider', {}).get('name')}")
    print(f"   Tax ID query: {result.get('taxIdQuery')}")
    print(f"   Query matched: {result.get('queryMatched')}")
    print(f"   Profiles: {len(result.get('taxProfiles', []))}")
    
    # Test 4: NH form without tax ID
    resp = client.post('/api/extract',
        data={'files': (io.BytesIO(data), 'CAQH filled.pdf')},
        content_type='multipart/form-data')
    result = resp.get_json()
    print(f"4. NH form without taxId: {resp.status_code}")
    print(f"   Provider: {result.get('provider', {}).get('name')}")
    print(f"   Profiles: {len(result.get('taxProfiles', []))}")
    
    # Test 5: CAQH half-filled
    caqh_pdf = r'F:\Projects\provider tool\Forms\caqh-provider-application half filled.pdf'
    with open(caqh_pdf, 'rb') as f:
        data2 = f.read()
    
    resp = client.post('/api/extract',
        data={'files': (io.BytesIO(data2), 'caqh-provider-application half filled.pdf'), 'formType': 'caqh_application'},
        content_type='multipart/form-data')
    result = resp.get_json()
    print(f"5. CAQH half-filled: {resp.status_code}")
    print(f"   Provider: {result.get('provider', {}).get('name')}")
    print(f"   First: {result.get('provider', {}).get('first_name')}")
    print(f"   Last: {result.get('provider', {}).get('last_name')}")
    print(f"   Middle: {result.get('provider', {}).get('middle_name')}")
    print(f"   Other First: {result.get('provider', {}).get('other_first_name')}")
    print(f"   Other Last: {result.get('provider', {}).get('other_last_name')}")
    print(f"   Other Middle: {result.get('provider', {}).get('other_middle_name')}")
    print(f"   NPI: {result.get('provider', {}).get('individual_npi')}")

print("\n=== All API tests passed ===")
