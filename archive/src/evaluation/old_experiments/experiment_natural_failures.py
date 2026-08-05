import json
import random
import numpy as np
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize, get_metrics_at_retention

# 1. LOAD DATA & TRAIN MODEL (Zero-Shot Setup)
print("Training gatekeeper on mutation data...")
data_short = load_data("dataset_mutation.jsonl")
X_train = np.array([featurize(e, "all") for e in data_short])
y_train = np.array([e["label"] for e in data_short])

model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 2. SELECT 10 THEOREMS & GENERATE "NATURAL" FAILURES
with open("new_thms_verified.json") as f:
    verified_thms = json.load(f)

test_subset = verified_thms[:10]
natural_eval_set = []

print("\nGenerating Natural-Style Failures for 10 theorems...")

for thm in test_subset:
    name = thm["name"]
    stmt = thm["stmt"]
    gold = thm["gold"]
    
    # --- A. The Valid Proof (Survival target) ---
    natural_eval_set.append({
        "theorem_name": name,
        "tokenized_tactics": gold, # featurize will tokenize if needed, but wait
        # Actually featurize expects 'tokenized_tactics' and 'raw_tactics'
        # My featurize function uses 'tokenized_tactics' from the entry.
        # I need to mimic the entry structure.
        "entry": {
            "theorem_name": name,
            "raw_tactics": gold,
            "tokenized_tactics": gold, # Simplifying: featurize handles normalization
            "label": 1
        }
    })
    
    # --- B. Truncated Failure (Search cut off) ---
    if len(gold) > 1:
        trunc = gold[:-1]
        natural_eval_set.append({
            "theorem_name": name,
            "entry": {
                "theorem_name": name,
                "raw_tactics": trunc,
                "tokenized_tactics": trunc,
                "label": 0,
                "type": "truncation"
            }
        })
    
    # --- C. Incorrect Terminal (LLM "Guessing" terminal) ---
    terminals = ["rfl", "simp", "assumption", "trivial"]
    wrong_terminal = gold[:-1] + [random.choice([t for t in terminals if t != gold[-1]])] if gold[-1] in terminals else gold + ["assumption"]
    natural_eval_set.append({
        "theorem_name": name,
        "entry": {
            "theorem_name": name,
            "raw_tactics": wrong_terminal,
            "tokenized_tactics": wrong_terminal,
            "label": 0,
            "type": "wrong_terminal"
        }
    })
    
    # --- D. Hallucinated Redundancy (LLM noise) ---
    redundant = gold + ["intro"] if "intro" not in gold else gold + ["simp"]
    natural_eval_set.append({
        "theorem_name": name,
        "entry": {
            "theorem_name": name,
            "raw_tactics": redundant,
            "tokenized_tactics": redundant,
            "label": 0,
            "type": "redundant"
        }
    })

# Helper to re-featurize (since my manual entries have raw=tokens for simplicity in this experiment)
def process_entry(e):
    # The featurize function in train_filter.py uses entry.get("tokenized_tactics")
    # I should ensure they are "processed" similar to generate_data.py tokenize()
    # But for a quick experiment, I'll just use the raw strings as tokens if they are in VOCAB.
    # Actually, let's use the real tokenize from generate_data if possible.
    VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    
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
X_eval = np.array([featurize(e, "all") for e in eval_entries])
probs = model.predict_proba(X_eval)[:, 1]

# Group by theorem to check survival
thm_to_results = {}
for i, e in enumerate(eval_entries):
    n = e["theorem_name"]
    if n not in thm_to_results: thm_to_results[n] = []
    thm_to_results[n].append({"score": probs[i], "label": e["label"], "type": e.get("type", "valid")})

# Survival @ 30% retention
survivals = 0
total_natural_failures = sum(1 for e in eval_entries if e["label"] == 0)
failures_filtered = 0

print("\n--- RESULTS: ECOLOGICAL VALIDITY TEST ---")
print(f"{'Theorem Name':<25} | {'Valid Rank':<10} | {'Succeeded?'}")
print("-" * 50)

for name, atts in thm_to_results.items():
    sorted_atts = sorted(atts, key=lambda x: x["score"], reverse=True)
    num_keep = max(1, int(len(atts) * 0.3))
    top_k = sorted_atts[:num_keep]
    
    valid_rank = next((i+1 for i, x in enumerate(sorted_atts) if x["label"] == 1), -1)
    success = any(x["label"] == 1 for x in top_k)
    if success: survivals += 1
    
    # Count filtered failures
    for x in sorted_atts[num_keep:]:
        if x["label"] == 0:
            failures_filtered += 1

    print(f"{name:<25} | {valid_rank:<10} | {success}")

print("-" * 50)
print(f"Theorem Survival @ 30% Retention: {survivals/len(thm_to_results)*100:.1f}% ({survivals}/{len(thm_to_results)})")
print(f"Natural Failures Filtered: {failures_filtered/total_natural_failures*100:.1f}% ({failures_filtered}/{total_natural_failures})")

# 4. QUALITATIVE EXAMPLES
print("\n--- QUALITATIVE EXAMPLES (TOP FILTERED FAILURES) ---")
all_failures = [e for e in eval_entries if e["label"] == 0]
all_failures_with_scores = zip(all_failures, probs[[i for i,e in enumerate(eval_entries) if e["label"]==0]])
sorted_failures = sorted(all_failures_with_scores, key=lambda x: x[1])

for f, score in sorted_failures[:5]:
    print(f"Score: {score:.4f} | Type: {f['type']:<15} | Tactics: {f['raw_tactics']}")
