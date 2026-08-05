import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from collections import Counter

DATA_FILE = "mathlib_massive_all.json"
SAMPLE_SIZE = 5000

def get_goal_head(state):
    # Simpler heuristic for Exp 6: Just first token after turnstile
    if '\u22a2' in state:
        goal_part = state.split('\u22a2')[1].strip()
        tokens = goal_part.split()
        return tokens[0] if tokens else "EMPTY"
    return "NO_TURNSTILE"

def run_experiments():
    print(f"Loading {SAMPLE_SIZE} samples for Exp 5 & 6...")
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    goals = []
    tactics = []
    heads = []
    
    count = 0
    valid_tactics = ["simp", "rw", "apply", "exact", "intro", "cases", "linarith", "ring", "have", "refine"]
    
    for thm in raw:
        for step in thm['proof_steps']:
            state = step['state_before']
            tac = step['tactic']
            first_word = tac.split()[0]
            
            if first_word not in valid_tactics: continue
            
            goals.append(state)
            tactics.append(first_word) # Predict TACTIC TYPE
            heads.append(get_goal_head(state))
            
            count += 1
            if count >= SAMPLE_SIZE: break
        if count >= SAMPLE_SIZE: break
        
    print(f"Data: {len(goals)} samples.")
    most_common = Counter(tactics).most_common(1)[0][1] / len(tactics)
    print(f"Majority Baseline Accuracy: {most_common*100:.1f}%")

    # --- EXPERIMENT 6: GOAL HEAD -> TACTIC TYPE ---
    print("\n[Experiment 6] Goal Head Baseline")
    # One-Hot Encode Heads
    # Actually just map string -> int
    head_vocab = {h: i for i, h in enumerate(set(heads))}
    X_head = [[head_vocab[h]] for h in heads] # Simple integer feature? No, need OneHot
    # Let's use simple Logistic Regression on Head String (Dummy Encoding)
    
    # Or strict mapping
    head_tactic_map = {}
    correct = 0
    # Train/Test Split
    split = int(0.8 * len(heads))
    train_h, test_h = heads[:split], heads[split:]
    train_t, test_t = tactics[:split], tactics[split:]
    
    # Train Rule: For each head, what is most common tactic?
    from collections import defaultdict
    rule = defaultdict(list)
    for h, t in zip(train_h, train_t):
        rule[h].append(t)
        
    best_rule = {h: Counter(ts).most_common(1)[0][0] for h, ts in rule.items()}
    
    # Test
    hits = 0
    for h, t in zip(test_h, test_t):
        pred = best_rule.get(h, "simp")
        if pred == t: hits += 1
        
    acc = hits / len(test_h)
    print(f"Goal Head -> Tactic Type Accuracy: {acc*100:.1f}%")
    if acc < 0.4:
        print(">> CONCLUSION: Goal Head is NOT enough. Context matters.")
        
    # --- EXPERIMENT 5: NEAREST NEIGHBOR COMPATIBILITY ---
    print("\n[Experiment 5] Nearest Neighbor Consistency")
    # TF-IDF on Goals
    vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
    X = vectorizer.fit_transform(goals)
    
    knn = NearestNeighbors(n_neighbors=2, metric='cosine')
    knn.fit(X)
    
    # Find Distance to NN
    distances, indices = knn.kneighbors(X)
    
    # Check if NN has same tactic
    matches = 0
    for i in range(len(goals)):
        my_idx = i
        nn_idx = indices[i][1] # 0 is self
        
        if tactics[my_idx] == tactics[nn_idx]:
            matches += 1
            
    consistency = matches / len(goals)
    print(f"NN Tactic Agreement: {consistency*100:.1f}%")
    print(f"Random Baseline Agreement: {most_common*100:.1f}%") # Approx
    
    lift = consistency - most_common
    print(f"Lift over Random: +{lift*100:.1f}%")
    
    if consistency > 0.6:
        print(">> CONCLUSION: Strong Local Structure. Similarity search works.")
    else:
        print(">> CONCLUSION: Weak Local Structure. Logic is non-local/complex.")


if __name__ == "__main__":
    run_experiments()
