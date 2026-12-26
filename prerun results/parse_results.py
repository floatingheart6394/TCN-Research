import pandas as pd
from collections import defaultdict

filename = 'stage2_output.txt' # Replace if required

# Test to category mapping
TEST_TO_CATEGORY = {
    'delete_client_404_no_client': 'CLIENT', 'get_client_404_no_client': 'CLIENT',
    'get_client_page_400_no_page': 'CLIENT', 'register_client_400_clientProfile': 'CLIENT',
    'register_client_400_clientType': 'CLIENT', 'register_client_404_no_user': 'CLIENT',
    'update_client_400_clientProfile': 'CLIENT', 'update_client_400_clientType': 'CLIENT',
    'update_client_404_clientId': 'CLIENT', 'update_client_404_ownerId': 'CLIENT',
    'authorization_code_client_id_missing_400': 'CODE', 'authorization_code_invalid_client_id_404': 'CODE',
    'authorization_code_invalid_password_401': 'CODE', 'authorization_code_missing_response_type_400': 'CODE',
    'authorization_code_response_not_code_400': 'CODE', 'code_challenge_invalid_format_pkce_400': 'CODE',
    'code_challenge_too_long_pkce_400': 'CODE', 'invalid_code_challenge_method_pkce_400': 'CODE',
    'code_challenge_too_short_pkce_400': 'PKCE', 'code_verifier_missing_pkce_400': 'PKCE',
    'code_verifier_too_long_pkce_400': 'PKCE', 'code_verifier_too_short_pkce_400': 'PKCE',
    'invalid_code_verifier_format_PKCE_400': 'PKCE', 'verification_failed_pkce_400': 'PKCE',
    'delete_token_404': 'REFTOK', 'get_token_404': 'REFTOK', 'get_token_page_400_no_page': 'REFTOK',
    'delete_service_404_no_service': 'SERVICE', 'get_service_404_no_service': 'SERVICE',
    'get_service_page_400_no_page': 'SERVICE', 'register_service_400_service_id': 'SERVICE',
    'register_service_400_service_type': 'SERVICE', 'register_service_404_no_user': 'SERVICE',
    'update_service_404_service_id': 'SERVICE', 'update_service_404_user_id': 'SERVICE',
    'access_token_auth_header_error_401': 'TOKEN', 'access_token_authorization_form_401': 'TOKEN',
    'access_token_client_id_not_found_404': 'TOKEN', 'access_token_client_secret_wrong_401': 'TOKEN',
    'access_token_form_urlencoded_400': 'TOKEN', 'access_token_illegal_grant_type_400': 'TOKEN',
    'access_token_missing_authorization_header_400': 'TOKEN',
    'delete_user_404_no_user': 'USER', 'get_user_404_no_user': 'USER',
    'get_user_page_400_no_page': 'USER', 'register_user_400_email_exists': 'USER',
    'register_user_400_no_password': 'USER', 'register_user_400_password_no_match': 'USER',
    'register_user_400_user_exists': 'USER', 'update_password_400_not_match': 'USER',
    'update_password_401_wrong_password': 'USER', 'update_password_404_user_not_found': 'USER',
    'update_user_404_no_user': 'USER'
}

# Parse file: look for "Test:", "Service", "F1 Score:" lines
results = defaultdict(dict)
current_test = current_service = None

with open(filename, 'r') as f:
    for line in f:
        line = line.strip()
        if line.startswith('Test:'):
            current_test = line.split('Test:')[1].strip()
        elif line.startswith('Service '):
            current_service = line.split('type set:')[-1].replace('Service', '').strip()
        elif line.startswith('F1 Score:') and current_test and current_service:
            results[current_test][current_service] = float(line.split(':')[1].strip())

# Convert to DataFrame
df = pd.DataFrame.from_dict(results, orient='index')
service_order = ['client', 'code', 'key', 'refresh-token', 'service', 'token', 'user']
df = df[[col for col in service_order if col in df.columns]].sort_index()

# Add category column
df.insert(0, 'category', df.index.map(lambda x: TEST_TO_CATEGORY.get(x, 'UNKNOWN')))

# Calculate category averages
category_avg = df.groupby('category')[service_order].mean()
category_avg.index.name = 'CATEGORY_AVG'

# Save full table and category averages (3 decimals)
df.round(3).to_csv('results_table.csv')
category_avg.round(3).to_csv('results_category_avg.csv')
print(f"Saved results_table.csv ({len(df)} tests) and results_category_avg.csv ({len(category_avg)} categories)")
