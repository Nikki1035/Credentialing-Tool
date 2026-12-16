import sys, os, io, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import app

nh_pdf = r'F:\Projects\provider tool\Forms\CAQH filled.pdf'

with app.test_client() as client:
    with open(nh_pdf, 'rb') as f:
        data = f.read()
    
    resp = client.post('/api/extract',
        data={'files': (io.BytesIO(data), 'CAQH filled.pdf'), 'taxId': '74-1234567'},
        content_type='multipart/form-data')
    result = resp.get_json()
    
    print("=== PROVIDER FIELDS ===")
    provider = result.get('provider', {})
    for key in sorted(provider.keys()):
        print(f"  {key}: {provider[key]}")
    
    print("\n=== TAX PROFILES ===")
    for tp in result.get('taxProfiles', []):
        print(f"  Tax ID: {tp.get('taxId')}")
        print(f"  Roles: {tp.get('roles')}")
        print(f"  Total Locations: {tp.get('totalLocations')}")
        for loc in tp.get('locations', []):
            print(f"    Location: {loc.get('role')} - {loc.get('city')}, {loc.get('state')}")
            for k, v in sorted(loc.items()):
                if v and k not in ('role', 'city', 'state', 'tax_id'):
                    print(f"      {k}: {v}")
