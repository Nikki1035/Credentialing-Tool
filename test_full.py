import sys, os, pickle
sys.path.insert(0, r'F:\Projects\provider tool\provider_final_setup\forms\PROVIDER OCR TOOL')
from extractor.profiles import extract_provider_data, detect_form_type
from extractor.resolver import resolve_provider

T = os.path.join(os.environ["TEMP"], "doc_cache")

# Test 1: NH filled with Tax ID filter
print("=" * 60)
print("TEST 1: NH filled with Tax ID filter 74-1234567")
d = pickle.load(open(os.path.join(T, "caqh_filled.pkl"), "rb"))
result = extract_provider_data(d, form_type="nh_caqh_data_form", tax_id_query="74-1234567")
print(f"  status: {result.get('status')}")
print(f"  provider_name: {result.get('provider', {}).get('name')}")
print(f"  tax_id: {result.get('taxIdQuery')}")
print(f"  tax_ids_found: {result.get('taxIdsFound')}")
print(f"  query_matched: {result.get('queryMatched')}")
print(f"  available_tax_ids: {result.get('availableTaxIds')}")

# Test 2: NH filled without Tax ID filter
print("\n" + "=" * 60)
print("TEST 2: NH filled without Tax ID filter")
result2 = extract_provider_data(d, form_type="nh_caqh_data_form")
print(f"  provider_name: {result2.get('provider', {}).get('name')}")
print(f"  tax_id: {result2.get('taxIdQuery')}")
print(f"  query_matched: {result2.get('queryMatched')}")

# Test 3: CAQH half-filled without Tax ID filter
print("\n" + "=" * 60)
print("TEST 3: CAQH half-filled without Tax ID filter")
d2 = pickle.load(open(os.path.join(T, "half.pkl"), "rb"))
result3 = extract_provider_data(d2, form_type="caqh_application")
print(f"  first_name: {result3.get('provider', {}).get('first_name')}")
print(f"  last_name: {result3.get('provider', {}).get('last_name')}")
print(f"  middle_name: {result3.get('provider', {}).get('middle_name')}")
print(f"  other_first_name: {result3.get('provider', {}).get('other_first_name')}")
print(f"  other_last_name: {result3.get('provider', {}).get('other_last_name')}")
print(f"  other_middle_name: {result3.get('provider', {}).get('other_middle_name')}")
print(f"  individual_npi: {result3.get('provider', {}).get('individual_npi')}")
print(f"  group_npi: {result3.get('provider', {}).get('group_npi')}")

# Test 4: Resolver with Tax ID filter
print("\n" + "=" * 60)
print("TEST 4: Resolver with Tax ID filter 74-1234567")
resolved = resolve_provider(d, tax_id_query="74-1234567")
print(f"  status: {resolved.get('status')}")
print(f"  tax_ids_found: {resolved.get('tax_ids_found')}")
print(f"  query_matched: {resolved.get('query_matched')}")
print(f"  available_tax_ids: {resolved.get('available_tax_ids')}")
print(f"  locations count: {len(resolved.get('locations', []))}")
if resolved.get('locations'):
    loc = resolved['locations'][0]
    print(f"  first location role: {loc.get('role')}")
    print(f"  first location tax_id: {loc.get('tax_id')}")
    print(f"  first location city: {loc.get('city')}")

# Test 5: Resolver without Tax ID filter
print("\n" + "=" * 60)
print("TEST 5: Resolver without Tax ID filter")
resolved5 = resolve_provider(d)
print(f"  status: {resolved5.get('status')}")
print(f"  tax_ids_found: {resolved5.get('tax_ids_found')}")
print(f"  query_matched: {resolved5.get('query_matched')}")
print(f"  available_tax_ids: {resolved5.get('available_tax_ids')}")
print(f"  locations count: {len(resolved5.get('locations', []))}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETED")
