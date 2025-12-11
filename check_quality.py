import pandas as pd
import pickle
from sklearn.metrics import silhouette_score, adjusted_rand_score

# --- 1. Load the "Brain" and Data ---
print("Loading model and data...")
with open('unsupervised_pack.pkl', 'rb') as f:
    artifacts = pickle.load(f)

kmeans = artifacts['kmeans']
scaler = artifacts['scaler']

# We need the original data to check against
df = pd.read_csv('balanced_dataset.csv')

# --- 2. Re-create the features (Same logic as training) ---
# (We must do this to get the X data matrix back)
import math


def get_features(address, chain):
    entropy = 0
    if address:
        for x in set(address):
            p_x = address.count(x) / len(address)
            entropy += - p_x * math.log2(p_x)

    btc_type = 3
    if str(address).startswith('1'):
        btc_type = 0
    elif str(address).startswith('3'):
        btc_type = 1
    elif str(address).startswith('bc1'):
        btc_type = 2

    chain_val = 1 if chain == 'ethereum_mainnet' else 0
    return [len(address), entropy, chain_val, btc_type]


X = []
for index, row in df.iterrows():
    X.append(get_features(str(row['address']).strip(), str(row['chain']).strip()))

# Scale it (Crucial!)
X_scaled = scaler.transform(X)

# Get the cluster labels the model assigns
predicted_clusters = kmeans.predict(X_scaled)

# --- 3. Calculate Scores ---
print("\n" + "=" * 40)
print(" MODEL PERFORMANCE REPORT")
print("=" * 40)

# Metric A: Silhouette Score (Internal Quality)
# Ranges from -1 to 1.
# +1 = Perfect separation (Clusters are far apart)
# 0 = Clusters overlap
print("Calculating Silhouette Score (might take a moment)...")
sil = silhouette_score(X_scaled, predicted_clusters)
print(f"Silhouette Score: {sil:.3f}")

if sil > 0.5:
    print("   (Excellent: Distinct, clear groups)")
elif sil > 0.25:
    print("   (Good: Some overlap, but visible structure)")
else:
    print("   (Weak: Clusters are very mashed together)")

# Metric B: Adjusted Rand Index (External Accuracy)
# This checks: "Did the Clustering actually find the categories from your CSV?"
# 1.0 = Perfect match with your original labels
# 0.0 = Random guessing
true_labels = df['your_category']  # The original labels
ari = adjusted_rand_score(true_labels, predicted_clusters)

print(f"\n Adjusted Rand Index (ARI): {ari:.3f}")
if ari > 0.4:
    print("   (Strong: The clusters align well with your categories)")
elif ari > 0.1:
    print("   (Moderate: Found some patterns, but not perfect alignment)")
else:
    print("   (Low: The clusters are totally different from your labels)")

print("=" * 40)