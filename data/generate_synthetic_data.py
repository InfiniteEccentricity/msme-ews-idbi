import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_data(n_borrowers=1000):
    print(f"Generating synthetic data for N={n_borrowers} MSME borrowers...")
    
    # 1. Generate base features (latent or raw)
    business_age_years = np.random.exponential(scale=6.0, size=n_borrowers) + 1.0
    business_age_years = np.clip(business_age_years, 1.0, 30.0)
    
    industry_categories = ['manufacturing', 'retail', 'services', 'textile', 'construction']
    industry_category = np.random.choice(industry_categories, size=n_borrowers, p=[0.25, 0.30, 0.20, 0.15, 0.10])
    
    regions = ['North', 'South', 'East', 'West', 'Central']
    region = np.random.choice(regions, size=n_borrowers, p=[0.25, 0.25, 0.20, 0.20, 0.10])
    
    # Unstructured stress latent variable (soft information from bank statement)
    # 0 = healthy transactional behavior, 1 = stressed transaction behavior
    unstructured_stress_latent = np.random.binomial(1, 0.25, size=n_borrowers)
    
    # Structured financial features, correlated with latent stress
    # Defaulting/stressed borrowers will have shifted distributions
    revenue_growth_pct = np.zeros(n_borrowers)
    debt_to_income = np.zeros(n_borrowers)
    debt_equity = np.zeros(n_borrowers)
    delayed_emis_count = np.zeros(n_borrowers, dtype=int)
    working_capital_utilization_pct = np.zeros(n_borrowers)
    gst_turnover_trend_pct = np.zeros(n_borrowers)
    
    for i in range(n_borrowers):
        if unstructured_stress_latent[i] == 1:
            # Stressed profile
            revenue_growth_pct[i] = np.random.normal(loc=-0.12, scale=0.10)
            debt_to_income[i] = np.random.normal(loc=0.60, scale=0.15)
            debt_equity[i] = np.random.normal(loc=3.2, scale=1.0)
            delayed_emis_count[i] = np.random.poisson(lam=2.5)
            working_capital_utilization_pct[i] = np.random.normal(loc=0.88, scale=0.08)
            gst_turnover_trend_pct[i] = np.random.normal(loc=-0.15, scale=0.08)
        else:
            # Healthy profile
            revenue_growth_pct[i] = np.random.normal(loc=0.14, scale=0.08)
            debt_to_income[i] = np.random.normal(loc=0.32, scale=0.10)
            debt_equity[i] = np.random.normal(loc=1.4, scale=0.4)
            delayed_emis_count[i] = np.random.poisson(lam=0.2)
            working_capital_utilization_pct[i] = np.random.normal(loc=0.52, scale=0.15)
            gst_turnover_trend_pct[i] = np.random.normal(loc=0.06, scale=0.06)
            
    # Clip values to realistic ranges
    revenue_growth_pct = np.clip(revenue_growth_pct, -0.60, 0.80)
    debt_to_income = np.clip(debt_to_income, 0.05, 1.50)
    debt_equity = np.clip(debt_equity, 0.1, 10.0)
    delayed_emis_count = np.clip(delayed_emis_count, 0, 6)
    working_capital_utilization_pct = np.clip(working_capital_utilization_pct, 0.0, 1.0)
    gst_turnover_trend_pct = np.clip(gst_turnover_trend_pct, -0.50, 0.40)
    
    # 2. Define default probability and assign labels
    # Logit formulation without intercept
    z_base = (
        - 3.5 * revenue_growth_pct 
        + 4.0 * debt_to_income 
        + 0.5 * debt_equity 
        + 0.8 * delayed_emis_count 
        + 3.0 * working_capital_utilization_pct 
        - 4.0 * gst_turnover_trend_pct 
        - 0.08 * business_age_years
        + 1.8 * unstructured_stress_latent
    )
    
    # Add industry risk premium
    industry_risk = {'manufacturing': 0.0, 'retail': 0.2, 'services': -0.1, 'textile': 0.4, 'construction': 0.6}
    for category, premium in industry_risk.items():
        z_base[industry_category == category] += premium
        
    # Calibrate intercept using binary search to get target default rate of ~10%
    low, high = -25.0, 5.0
    target_rate = 0.10
    for _ in range(100):
        mid = (low + high) / 2
        pds = 1.0 / (1.0 + np.exp(-(z_base + mid)))
        if np.mean(pds) < target_rate:
            low = mid
        else:
            high = mid
            
    intercept = (low + high) / 2
    pd_latent = 1.0 / (1.0 + np.exp(-(z_base + intercept)))
    
    # Sample defaults using calibrated probability
    # We want default rate ~8-12%
    will_default_12mo = np.zeros(n_borrowers, dtype=int)
    for i in range(n_borrowers):
        will_default_12mo[i] = 1 if np.random.random() < pd_latent[i] else 0
        
    actual_default_rate = np.mean(will_default_12mo)
    print(f"Calibrated default rate: {actual_default_rate * 100:.2f}% ({np.sum(will_default_12mo)} defaults)")
    
    # 3. Generate text snippets based on unstructured stress flag, with some noise
    # Mismatch rate ~15%
    is_text_distressed = np.copy(unstructured_stress_latent)
    flip_indices = np.random.choice(n_borrowers, size=int(n_borrowers * 0.15), replace=False)
    for idx in flip_indices:
        is_text_distressed[idx] = 1 - is_text_distressed[idx]
        
    # Text snippet template pools
    distressed_templates_s1 = [
        "Account shows frequent overdraws close to the overdraft limit.",
        "Frequent utilization of the full cash credit limit is observed throughout the month.",
        "Average monthly balance has dropped significantly over the last two quarters.",
        "Working capital account is repeatedly overdrawn with multiple minor breach alerts.",
        "A series of outward clearing requests were rejected due to insufficient funds."
    ]
    distressed_templates_s2 = [
        "We noted at least {returns} instances of cheque returns due to insufficient funds.",
        "Delayed payments to key vendors were flagged in the transaction logs, averaging {days} days late.",
        "Delayed salary disbursements to employees occurred twice in the last quarter.",
        "Direct debit transactions failed on {fails} occasions during the billing cycle.",
        "Inward clearing volumes show a sharp decline of {decline}% month-on-month."
    ]
    distressed_templates_s3 = [
        "The borrower's cash flow indicates temporary liquidity constraints.",
        "Immediate close monitoring is recommended due to erratic cash flows.",
        "Signs of working capital stress require further review before next renewal.",
        "Unexplained debit transfers to sister concerns warrant immediate audit.",
        "Debt serviceability appears highly strained under current cash inflow levels."
    ]
    
    healthy_templates_s1 = [
        "Account maintains a healthy credit balance and comfortable headroom.",
        "Average daily balance remains robust and well above the minimum requirements.",
        "Cash credit utilization remains low, averaging under 40%.",
        "Regular inflows keep the operational account comfortably in surplus.",
        "Transaction velocity is high with substantial credit ledger balances."
    ]
    healthy_templates_s2 = [
        "All automated vendor payments and EMIs were cleared on the first presentation.",
        "Salary payouts and statutory dues are processed punctually on the 1st of every month.",
        "No cheque returns or outward clearing failures were observed in the last 180 days.",
        "Operational transactions reflect steady, recurring payments to regular suppliers.",
        "Average transactional credit-to-debit ratio remains healthy at {ratio}x."
    ]
    healthy_templates_s3 = [
        "Overall account conduct is satisfactory with steady business turnover.",
        "Cash flow velocity indicates stable operational health and growth.",
        "The borrower maintains a clean repayment track record with stable inflows.",
        "Strong operational liquidity suggests low immediate credit risk.",
        "Steady revenue receipts align well with debt repayment schedule."
    ]
    
    text_snippets = []
    for i in range(n_borrowers):
        if is_text_distressed[i] == 1:
            s1 = random.choice(distressed_templates_s1)
            # Inject random numbers to vary wording
            s2 = random.choice(distressed_templates_s2).format(
                returns=random.randint(2, 5),
                days=random.randint(15, 45),
                fails=random.randint(3, 6),
                decline=random.randint(20, 45)
            )
            s3 = random.choice(distressed_templates_s3)
        else:
            s1 = random.choice(healthy_templates_s1)
            s2 = random.choice(healthy_templates_s2).format(
                ratio=round(random.uniform(1.1, 1.5), 2)
            )
            s3 = random.choice(healthy_templates_s3)
            
        snippet = f"{s1} {s2} {s3}"
        text_snippets.append(snippet)
        
    # 4. Compile into DataFrame
    df = pd.DataFrame({
        'borrower_id': [f"BRW_{i+1:04d}" for i in range(n_borrowers)],
        'revenue_growth_pct': revenue_growth_pct,
        'debt_to_income': debt_to_income,
        'debt_equity': debt_equity,
        'delayed_emis_count': delayed_emis_count,
        'working_capital_utilization_pct': working_capital_utilization_pct,
        'gst_turnover_trend_pct': gst_turnover_trend_pct,
        'business_age_years': business_age_years,
        'industry_category': industry_category,
        'region': region,
        'text_snippet': text_snippets,
        'will_default_12mo': will_default_12mo,
        'is_text_distressed_latent': is_text_distressed  # useful for validation, but we won't feed this directly to ML
    })
    
    # 5. Split train/test (80/20) stratified on label
    train_idx, test_idx = train_test_split(
        df.index, 
        test_size=0.20, 
        stratify=df['will_default_12mo'], 
        random_state=42
    )
    
    df['split'] = 'train'
    df.loc[test_idx, 'split'] = 'test'
    
    # Make sure output directories exist
    os.makedirs('data', exist_ok=True)
    
    # Save dataset
    output_path = 'data/synthetic_borrowers.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")
    
    # 6. Verification and statistics
    print("\n--- Verification Report ---")
    print(f"Total borrowers: {len(df)}")
    print(f"Train split size: {len(df[df['split'] == 'train'])} ({len(df[df['split'] == 'train'])/len(df)*100:.1f}%)")
    print(f"Test split size: {len(df[df['split'] == 'test'])} ({len(df[df['split'] == 'test'])/len(df)*100:.1f}%)")
    
    print("\nClass Balance:")
    train_defaults = df[df['split'] == 'train']['will_default_12mo'].sum()
    train_total = len(df[df['split'] == 'train'])
    test_defaults = df[df['split'] == 'test']['will_default_12mo'].sum()
    test_total = len(df[df['split'] == 'test'])
    print(f"  Train defaults: {train_defaults}/{train_total} ({train_defaults/train_total*100:.2f}%)")
    print(f"  Test defaults: {test_defaults}/{test_total} ({test_defaults/test_total*100:.2f}%)")
    
    # Calculate simple correlation between distress text features and default label
    # Let's count occurrences of keywords in text snippets as a proxy for text sentiment
    distress_keywords = ['return', 'delayed', 'fail', 'stress', 'overdraw', 'decline', 'strain']
    has_keyword = df['text_snippet'].str.lower().apply(lambda x: any(kw in x for kw in distress_keywords)).astype(int)
    correlation = df['will_default_12mo'].corr(has_keyword)
    print(f"\nCorrelation between default label and keyword-based text distress: {correlation:.4f}")
    
    print("\nSample Stressed Borrower (will_default_12mo = 1):")
    sample_def = df[df['will_default_12mo'] == 1].head(1)
    if not sample_def.empty:
        print(f"  ID: {sample_def['borrower_id'].values[0]}")
        print(f"  Rev Growth: {sample_def['revenue_growth_pct'].values[0]*100:.1f}%")
        print(f"  DTI: {sample_def['debt_to_income'].values[0]:.2f}")
        print(f"  Delayed EMIs: {sample_def['delayed_emis_count'].values[0]}")
        print(f"  WC Util: {sample_def['working_capital_utilization_pct'].values[0]*100:.1f}%")
        print(f"  GST Trend: {sample_def['gst_turnover_trend_pct'].values[0]*100:.1f}%")
        print(f"  Text: \"{sample_def['text_snippet'].values[0]}\"")
        
    print("\nSample Healthy Borrower (will_default_12mo = 0):")
    sample_hlth = df[df['will_default_12mo'] == 0].head(1)
    if not sample_hlth.empty:
        print(f"  ID: {sample_hlth['borrower_id'].values[0]}")
        print(f"  Rev Growth: {sample_hlth['revenue_growth_pct'].values[0]*100:.1f}%")
        print(f"  DTI: {sample_hlth['debt_to_income'].values[0]:.2f}")
        print(f"  Delayed EMIs: {sample_hlth['delayed_emis_count'].values[0]}")
        print(f"  WC Util: {sample_hlth['working_capital_utilization_pct'].values[0]*100:.1f}%")
        print(f"  GST Trend: {sample_hlth['gst_turnover_trend_pct'].values[0]*100:.1f}%")
        print(f"  Text: \"{sample_hlth['text_snippet'].values[0]}\"")

if __name__ == "__main__":
    generate_data(n_borrowers=1000)
