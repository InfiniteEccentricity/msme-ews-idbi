import os
import json
import time
import pandas as pd
import google.generativeai as genai
from google.api_core.exceptions import GoogleAPICallError

# Load API Key from C:\Users\anu19\.env or environment
def load_env():
    # Try local environment first
    if os.environ.get('GEMINI_API_KEY'):
        return True
    
    # Try .env files
    for path in ['C:/Users/anu19/.env', os.path.expanduser('~/.env'), '.env']:
        if os.path.exists(path):
            with open(path, 'r') as f:
                for line in f:
                    if '=' in line:
                        k, v = line.strip().split('=', 1)
                        if k == 'GEMINI_API_KEY':
                            os.environ['GEMINI_API_KEY'] = v
                            return True
    return False

# Load env variables
if not load_env():
    raise ValueError("GEMINI_API_KEY not found in environment or .env files.")

# Configure Gemini API
genai.configure(api_key=os.environ['GEMINI_API_KEY'])

# Settings for rate limits and batching
SUBSET_LIMIT = 250  # Limit to 250 borrowers for speed and rate-limit compliance
DELAY_SEC = 1.0     # 1 second delay between calls
MAX_RETRIES = 3     # Maximum retries on rate limits

CACHE_FILE = 'models/llm_features_cache.json'
LOGS_FILE = 'data/llm_extraction_logs.jsonl'
OUTPUT_FILE = 'data/llm_extracted_features.csv'

# Mapping categories to ordinals
LIQUIDITY_MAP = {'low': 0, 'medium': 1, 'high': 2}
STABILITY_MAP = {'improving': 0, 'stable': 1, 'declining': 2}
CONCERN_MAP = {'no': 0, 'yes': 1}

PROMPT_TEMPLATE = """
You are a senior credit risk analyst. Analyze this brief transactional/bank statement note for an MSME borrower and extract specific risk features.

Borrower Note:
"{text}"

Return a JSON object with EXACTLY these keys (do not add any markdown formatting, just raw JSON):
- liquidity_stress: must be one of "low", "medium", "high"
- operational_stability: must be one of "improving", "stable", "declining"
- cash_flow_concern: must be one of "yes", "no"
- confidence: a float between 0.0 and 1.0 representing your confidence in this extraction
"""

def call_gemini_with_retry(model, prompt, borrower_id):
    for attempt in range(MAX_RETRIES + 1):
        try:
            # Set response mime type to JSON to guarantee structured output
            response = model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            # Try to parse the output as JSON to confirm correctness
            parsed = json.loads(response.text.strip())
            return response.text, parsed
        except (GoogleAPICallError, Exception) as e:
            # Check if it's a rate limit (429) or temporary service issue
            err_msg = str(e)
            if "429" in err_msg or "ResourceExhausted" in err_msg or "Quota exceeded" in err_msg:
                wait_time = 5.0 * (attempt + 1)
                print(f"Rate limit hit for {borrower_id}. Retrying in {wait_time}s... (Attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(wait_time)
            else:
                print(f"Error calling Gemini API for {borrower_id}: {err_msg}")
                if attempt == MAX_RETRIES:
                    raise e
                time.sleep(1.0)
    raise RuntimeError(f"Failed to call Gemini API for {borrower_id} after {MAX_RETRIES} retries.")

def run_extraction():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 1. Load dataset
    print("Loading synthetic borrowers dataset...")
    df = pd.read_csv('data/synthetic_borrowers.csv')
    
    # Filter to the subset of borrowers to process
    df_subset = df.head(SUBSET_LIMIT).copy()
    print(f"Targeting first {len(df_subset)} borrowers for LLM feature extraction...")
    
    # 2. Load existing cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                cache = json.load(f)
            print(f"Loaded {len(cache)} cached entries from {CACHE_FILE}")
        except Exception as e:
            print(f"Error reading cache, starting fresh: {e}")
            
    # 3. Setup Gemini Model
    model = genai.GenerativeModel('gemini-3.5-flash')
    
    # Open logs file in append mode
    logs_f = open(LOGS_FILE, 'a')
    
    successful_extractions = 0
    failed_extractions = 0
    
    print("\nStarting Gemini API calls...")
    extracted_rows = []
    
    for idx, row in df_subset.iterrows():
        b_id = row['borrower_id']
        text = row['text_snippet']
        
        # Check cache
        if b_id in cache:
            # Entry in cache
            parsed = cache[b_id]['parsed']
            extracted_rows.append({
                'borrower_id': b_id,
                'llm_liquidity_stress': LIQUIDITY_MAP.get(parsed.get('liquidity_stress', '').lower(), 1),
                'llm_operational_stability': STABILITY_MAP.get(parsed.get('operational_stability', '').lower(), 1),
                'llm_cash_flow_concern': CONCERN_MAP.get(parsed.get('cash_flow_concern', '').lower(), 0),
                'llm_confidence': parsed.get('confidence', 0.8)
            })
            successful_extractions += 1
            continue
            
        print(f"Processing {b_id} ({successful_extractions + failed_extractions + 1}/{len(df_subset)})...")
        prompt = PROMPT_TEMPLATE.format(text=text)
        
        try:
            raw_response, parsed = call_gemini_with_retry(model, prompt, b_id)
            
            # Log raw output
            log_entry = {
                'borrower_id': b_id,
                'timestamp': time.time(),
                'text_snippet': text,
                'raw_response': raw_response,
                'parsed': parsed
            }
            logs_f.write(json.dumps(log_entry) + '\n')
            logs_f.flush()
            
            # Update cache
            cache[b_id] = {'parsed': parsed}
            with open(CACHE_FILE, 'w') as f:
                json.dump(cache, f, indent=4)
                
            # Map values and append
            extracted_rows.append({
                'borrower_id': b_id,
                'llm_liquidity_stress': LIQUIDITY_MAP.get(parsed.get('liquidity_stress', '').lower(), 1),
                'llm_operational_stability': STABILITY_MAP.get(parsed.get('operational_stability', '').lower(), 1),
                'llm_cash_flow_concern': CONCERN_MAP.get(parsed.get('cash_flow_concern', '').lower(), 0),
                'llm_confidence': parsed.get('confidence', 0.8)
            })
            successful_extractions += 1
            
            # Rate limit politeness delay
            time.sleep(DELAY_SEC)
            
        except Exception as e:
            print(f"Skipping {b_id} due to extraction failure.")
            failed_extractions += 1
            
    logs_f.close()
    
    # 4. Save extracted features to CSV
    extracted_df = pd.DataFrame(extracted_rows)
    extracted_df.to_csv(OUTPUT_FILE, index=False)
    
    print("\n--- LLM Extraction Summary ---")
    print(f"Total processed: {len(df_subset)}")
    print(f"Successfully extracted & parsed: {successful_extractions}")
    print(f"Failed: {failed_extractions}")
    print(f"Extracted features saved to {OUTPUT_FILE}")
    
    # Simple validation spot-check
    print("\nSanity Spot Check (First 3 Extracted Rows):")
    for i, row in extracted_df.head(3).iterrows():
        b_id = row['borrower_id']
        source_text = df_subset[df_subset['borrower_id'] == b_id]['text_snippet'].values[0]
        print(f"\nBorrower: {b_id}")
        print(f"  Text: \"{source_text}\"")
        print(f"  Extracted: Liquidity St= {row['llm_liquidity_stress']}, Stability= {row['llm_operational_stability']}, Cash Concern= {row['llm_cash_flow_concern']}, Conf= {row['llm_confidence']:.2f}")

if __name__ == "__main__":
    run_extraction()
