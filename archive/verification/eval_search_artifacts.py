import json
import numpy as np
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize, get_metrics_at_retention

# 1. LOAD DATA & TRAIN MODEL (Mutation-based)
print("Training gatekeeper on mutation data...")
data_short = load_data("dataset_mutation.jsonl")
X_train = np.array([featurize(e, "all") for e in data_short])
y_train = np.array([e["label"] for e in data_short])

model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 2. LOAD SEARCH ARTIFACTS
print("\nLoading authentic search artifacts...")
artifacts = load_data("search_artifacts_v2.jsonl")

# Clean artifacts to match expected format (tokenize)
VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}

def process_search_artifact(e):
    raw = e["raw_tactics"]
    tokens = []
    for t in raw:
        head = t.strip().strip('()').split()[0].lower()
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    e["tokenized_tactics"] = tokens
    return e

eval_entries = [process_search_artifact(e) for e in artifacts]

# 3. EVALUATE
X_eval = np.array([featurize(e, "all") for e in eval_entries])
probs = model.predict_proba(X_eval)[:, 1]

# Overall filtering performance
total_failures = sum(1 for e in eval_entries if e["label"] == 0)
failures_filtered_30 = 0
failures_filtered_50 = 0

# Retention threshold calculation
# In a real scenario, we might want to see how many of the "highest junk" we catch
threshold_30 = np.percentile(probs, 70) 
threshold_50 = np.percentile(probs, 50)

for i, e in enumerate(eval_entries):
    if e["label"] == 0:
        if probs[i] < threshold_30: failures_filtered_30 += 1
        if probs[i] < threshold_50: failures_filtered_50 += 1

print("\n--- RESULTS: SEARCH ARTIFACT FILTERING ---")
print(f"Total Authentic Search Failures: {total_failures}")
print(f"Failures Filtered @ 30% retention: {failures_filtered_30/total_failures*100:.1f}% ({failures_filtered_30})")
print(f"Failures Filtered @ 50% retention: {failures_filtered_50/total_failures*100:.1f}% ({failures_filtered_50})")

# Check if valid proofs (if any survived the 100 node limit) were preserved
valid_count = sum(1 for e in eval_entries if e["label"] == 1)
if valid_count > 0:
    valid_survived_30 = sum(1 for i, e in enumerate(eval_entries) if e["label"] == 1 and probs[i] >= threshold_30)
    print(f"Valid Search Proofs Preserved @ 30%: {valid_survived_30/valid_count*100:.1f}% ({valid_survived_30}/{valid_count})")
else:
    print("Pre-requisite: No successful proofs found in this short search run.")

# Show qualitative "Gravel" examples
print("\n--- EXAMPLES OF FILTERED SEARCH 'GRAVEL' ---")
failure_indices = [i for i,e in enumerate(eval_entries) if e["label"] == 0]
sorted_f_indices = sorted(failure_indices, key=lambda i: probs[i])

for idx in sorted_f_indices[:10]:
    e = eval_entries[idx]
    print(f"Score: {probs[idx]:.4f} | Path: {e['raw_tactics']}")
