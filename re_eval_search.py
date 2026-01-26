import json
import joblib
import numpy as np
from re_eval_core import featurize, load_data

model = joblib.load("gatekeeper_model_expanded.pkl")
artifacts = load_data("search_artifacts_v2.jsonl")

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
X_eval = np.array([featurize(e) for e in eval_entries])
probs = model.predict_proba(X_eval)[:, 1]

total_failures = sum(1 for e in eval_entries if e["label"] == 0)
threshold_30 = np.percentile(probs, 70) 
failures_filtered_30 = sum(1 for i,e in enumerate(eval_entries) if e["label"] == 0 and probs[i] < threshold_30)

valid_count = sum(1 for e in eval_entries if e["label"] == 1)
valid_survived_30 = sum(1 for i,e in enumerate(eval_entries) if e["label"] == 1 and probs[i] >= threshold_30)

print("\n--- RESULTS: SEARCH ARTIFACT FILTERING (MASSIVE MODEL) ---")
print(f"Total Authentic Search Failures: {total_failures}")
print(f"Failures Filtered @ 30%: {failures_filtered_30/total_failures*100:.1f}%")
if valid_count > 0:
    print(f"Valid Search Proofs Preserved @ 30%: {valid_survived_30/valid_count*100:.1f}% ({valid_survived_30}/{valid_count})")
else:
    print("No valid proofs in artifacts.")
