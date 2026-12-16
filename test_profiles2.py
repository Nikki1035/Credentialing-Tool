import sys, os, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.profiles import extract_provider_data, detect_form_type

T = os.path.join(os.environ["TEMP"], "doc_cache")

# Test NH filled
d = pickle.load(open(os.path.join(T, "caqh_filled.pkl"), "rb"))
ft = detect_form_type(d)
print(f"NH form type: {ft}")

result = extract_provider_data(d, form_type=ft, tax_id_query="74-1234567")
print(f"NH result status: {result.get('status')}")
print(f"NH provider name: {result.get('provider', {}).get('name')}")
print(f"NH tax IDs found: {result.get('taxIdsFound')}")
print(f"NH query matched: {result.get('queryMatched')}")
print(f"NH available tax IDs: {result.get('availableTaxIds')}")

print()

# Test half-filled CAQH application
d2 = pickle.load(open(os.path.join(T, "half.pkl"), "rb"))
ft2 = detect_form_type(d2)
print(f"CAQH half form type: {ft2}")

result2 = extract_provider_data(d2, form_type=ft2, tax_id_query=None)
print(f"CAQH result status: {result2.get('status')}")
print(f"CAQH first name: {result2.get('provider', {}).get('first_name')}")
print(f"CAQH last name: {result2.get('provider', {}).get('last_name')}")
print(f"CAQH middle name: {result2.get('provider', {}).get('middle_name')}")
print(f"CAQH other first: {result2.get('provider', {}).get('other_first_name')}")
print(f"CAQH other last: {result2.get('provider', {}).get('other_last_name')}")
print(f"CAQH other middle: {result2.get('provider', {}).get('other_middle_name')}")
print(f"CAQH tax ID: {result2.get('provider', {}).get('tax_id')}")
print(f"CAQH group NPI: {result2.get('provider', {}).get('group_npi')}")
print(f"CAQH query matched: {result2.get('queryMatched', 'N/A')}")
