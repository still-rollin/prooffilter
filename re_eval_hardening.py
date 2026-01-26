import json
import joblib
import random
import numpy as np
from re_eval_core import featurize, load_data

# 1. LOAD EXPANDED MODEL
print("Loading MASSIVE gatekeeper model...")
model = joblib.load("gatekeeper_model_expanded.pkl")

# 2. SELECT 10 THEOREMS & GENERATE "NATURAL" FAILURES
with open("new_thms_verified.json") as f:
    verified_thms = json.load(f)

test_subset = verified_thms[:10]
natural_eval_set = []

print("\nGenerating Natural-Style Failures for 10 theorems...")

for thm in test_subset:
    name = thm["name"]
    gold = thm["gold"]
    
    # Valid
    natural_eval_set.append({
        "theorem_name": name,
        "entry": {"theorem_name": name, "raw_tactics": gold, "label": 1}
    })
    
    # Truncated
    if len(gold) > 1:
        trunc = gold[:-1]
        natural_eval_set.append({
            "theorem_name": name,
            "entry": {"theorem_name": name, "raw_tactics": trunc, "label": 0, "type": "truncation"}
        })
    
    # Incorrect Terminal
    terminals = ["rfl", "simp", "assumption", "trivial"]
    wrong_terminal = gold[:-1] + [random.choice([t for t in terminals if t != gold[-1]])] if gold[-1] in terminals else gold + ["assumption"]
    natural_eval_set.append({
        "theorem_name": name,
        "entry": {"theorem_name": name, "raw_tactics": wrong_terminal, "label": 0, "type": "wrong_terminal"}
    })
    
    # Redundancy
    redundant = gold + ["intro"] if "intro" not in gold else gold + ["simp"]
    natural_eval_set.append({
        "theorem_name": name,
        "entry": {"theorem_name": name, "raw_tactics": redundant, "label": 0, "type": "redundant"}
    })

VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}

def process_entry(e):
    raw = e["raw_tactics"]
    tokens = []
    for t in raw:
        head = t.strip().strip('()').split()[0].lower()
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    e["tokenized_tactics"] = tokens
    return e

eval_entries = [process_entry(item["entry"]) for item in natural_eval_set]

# 3. EVALUATE
X_eval = np.array([featurize(e) for e in eval_entries])
probs = model.predict_proba(X_eval)[:, 1]

thm_to_results = {}
for i, e in enumerate(eval_entries):
    n = e["theorem_name"]
    if n not in thm_to_results: thm_to_results[n] = []
    thm_to_results[n].append({"score": probs[i], "label": e["label"], "type": e.get("type", "valid")})

survivals = 0
total_natural_failures = sum(1 for e in eval_entries if e["label"] == 0)
failures_filtered = 0

print("\n--- RESULTS: HARDENING TEST (MASSIVE MODEL) ---")
print(f"{'Theorem Name':<25} | {'Valid Rank':<10} | {'Succeeded?'}")
print("-" * 50)

for name, atts in thm_to_results.items():
    sorted_atts = sorted(atts, key=lambda x: x["score"], reverse=True)
    num_keep = max(1, int(len(atts) * 0.3))
    top_k = sorted_atts[:num_keep]
    
    valid_rank = next((i+1 for i, x in enumerate(sorted_atts) if x["label"] == 1), -1)
    success = any(x["label"] == 1 for x in top_k)
    if success: survivals += 1
    
    for x in sorted_atts[num_keep:]:
        if x["label"] == 0: failures_filtered += 1
    print(f"{name:<25} | {valid_rank:<10} | {success}")

print("-" * 50)
print(f"Theorem Survival @ 30%: {survivals/len(thm_to_results)*100:.1f}%")
print(f"Natural Failures Filtered: {failures_filtered/total_natural_failures*100:.1f}%")
