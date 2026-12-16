import sys, os, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.profiles import extract_provider_data, detect_form_type

T = os.path.join(os.environ["TEMP"], "doc_cache")

# Test NH filled
d = pickle.load(open(os.path.join(T, "caqh_filled.pkl"), "rb"))
ft = detect_form_type(d)
print(f"NH form type: {ft}")

result = extract_provider_data(d, form_type=ft, tax_id_query="74-1234567")
print(f"NH result keys: {list(result.keys())}")
print(f"NH full result: {result}")

print()

# Test half-filled CAQH application
d2 = pickle.load(open(os.path.join(T, "half.pkl"), "rb"))
ft2 = detect_form_type(d2)
print(f"CAQH half form type: {ft2}")

result2 = extract_provider_data(d2, form_type=ft2, tax_id_query=None)
print(f"CAQH result keys: {list(result2.keys())}")
print(f"CAQH full result: {result2}")
