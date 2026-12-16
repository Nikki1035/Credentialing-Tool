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
    
    print("=== FULL RESULT ===")
    print(json.dumps(result, indent=2))
