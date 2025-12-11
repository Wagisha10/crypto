import pandas as pd

# Load your balanced dataset
df = pd.read_csv('balanced_dataset.csv')

print("="*60)
print("DATA QUALITY ANALYSIS")
print("="*60)

# 1. Check for duplicates
print("\n1. DUPLICATE CHECK:")
print(f"   Total addresses: {len(df):,}")
print(f"   Unique addresses: {df['address'].nunique():,}")
print(f"   Duplicates: {len(df) - df['address'].nunique():,}")

if len(df) != df['address'].nunique():
    print("WARNING: Duplicates found!")
    duplicates = df[df['address'].duplicated(keep=False)]
    print(f"\n   Duplicate examples:")
    print(duplicates[['address', 'chain', 'your_category']].head(10))
else:
    print("No duplicates")

# 2. Check for missing values
print("\n2. MISSING VALUES:")
missing = df.isnull().sum()
print(missing)
if missing.sum() == 0:
    print("No missing values in critical columns")
else:
    print("Missing values detected")

# 3. Check address format validity
print("\n3. ADDRESS FORMAT CHECK:")

# Bitcoin address patterns
df_btc = df[df['chain'] == 'bitcoin_mainnet'].copy()
print(f"\n   Bitcoin addresses: {len(df_btc):,}")

# Check for common Bitcoin prefixes
btc_prefixes = df_btc['address'].str[:2].value_counts()
print(f"   Bitcoin address prefixes:")
print(btc_prefixes.head(10))

# Ethereum address patterns
df_eth = df[df['chain'] == 'ethereum_mainnet'].copy()
print(f"\n   Ethereum addresses: {len(df_eth):,}")

# Check Ethereum format (should start with 0x and be 42 chars)
eth_valid = df_eth['address'].str.match(r'^0x[a-fA-F0-9]{40}$')
print(f"   Valid Ethereum format: {eth_valid.sum():,} / {len(df_eth):,}")
if eth_valid.sum() != len(df_eth):
    invalid_eth = df_eth[~eth_valid]
    print(f"Invalid Ethereum addresses found:")
    print(invalid_eth[['address', 'your_category']].head(5))

# 4. Check category distribution balance
print("\n4. CATEGORY BALANCE CHECK:")
category_dist = df['your_category'].value_counts()
print(category_dist)
if category_dist.std() < 10:
    print("    Perfectly balanced")
else:
    print("Slight imbalance detected")

# 5. Check for unusual patterns
print("\n5. UNUSUAL PATTERN CHECK:")

# Check address lengths
print(f"\n   Bitcoin address lengths:")
btc_lengths = df_btc['address'].str.len().value_counts().sort_index()
print(btc_lengths.head(10))

print(f"\n   Ethereum address lengths:")
eth_lengths = df_eth['address'].str.len().value_counts().sort_index()
print(eth_lengths)

# 6. Check source quality distribution
print("\n6. SOURCE QUALITY CHECK:")
source_dist = df.groupby(['your_category', 'source']).size().unstack(fill_value=0)
print(source_dist)

# 7. Sample addresses to visually inspect
print("\n7. SAMPLE ADDRESSES FOR MANUAL INSPECTION:")
print("\n   Bitcoin samples:")
print(df_btc[['address', 'your_category', 'categories', 'source']].sample(5))

print("\n   Ethereum samples:")
print(df_eth[['address', 'your_category', 'categories', 'source']].sample(5))

# 8. Check for potential test/fake addresses
print("\n8. POTENTIAL TEST ADDRESS CHECK:")
# Look for addresses with repetitive patterns
btc_repetitive = df_btc[df_btc['address'].str.contains(r'(.)\1{5,}', regex=True)]
print(f"   Bitcoin addresses with 6+ repeated chars: {len(btc_repetitive)}")
if len(btc_repetitive) > 0:
    print(btc_repetitive[['address', 'your_category']].head(3))

print("\n" + "="*60)
print("RECOMMENDATION:")
print("="*60)