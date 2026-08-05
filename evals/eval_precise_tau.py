import json, random, torch
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# ── Setup ──────────────────────────────────
with open("models/universal_vocab.json") as f:
    vocab = json.load(f)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)
try:
    model.load_state_dict(torch.load("models/massive_neural_filter.pth", map_location=device, weights_only=True))
except: pass
model.eval()
encoder = DataEncoder(vocab, max_seq=128)

# ── Data Loading ───────────────────────────
all_data = []
for file in ["data/mathlib_dataset_combined.json", "data/mathlib_dataset_final.json"]:
    try:
        data = json.load(open(file))
        if isinstance(data, list): all_data.extend(data)
    except: pass

valid_samples = []
for d in all_data:
    stmt = d.get('stmt', ''); gold = d.get('gold', [])
    if not stmt or not gold: continue
    tac = gold[0] if isinstance(gold, list) else gold
    valid_samples.append((stmt, str(tac)))

unique_valid = list({(s, t) for s, t in valid_samples})
random.seed(42); random.shuffle(unique_valid)
unique_valid = unique_valid[:1000]

# Pre-score all valid samples to avoid re-encoding
valid_scores = []
for s, t in unique_valid:
    sp, sr = fast_symbolic_filter(s, t)
    if sp:
        inp, seg = encoder.encode(s, t)
        with torch.no_grad():
            ns = torch.sigmoid(model(inp.to(device), seg.to(device))).item()
        valid_scores.append(ns)
    else: valid_scores.append(0.0)

# Pre-score all invalid samples
invalid_samples = []
for s, t in unique_valid:
    r = random.random()
    if r < 0.4:
         bt, gt = random.choice([("rw [h_fake]", "hallucination"), ("apply f_lemma", "hallucination")])
    elif r < 0.8:
         bt, gt = " ".join(t.split()[:1] + ["h_" + str(random.randint(100, 999))]), "ident_mutation"
    else:
         bt, gt = t + " @#", "junk"
    
    sp, sr = fast_symbolic_filter(s, bt)
    ns = 0.0
    if sp:
        inp, seg = encoder.encode(s, bt)
        with torch.no_grad():
            ns = torch.sigmoid(model(inp.to(device), seg.to(device))).item()
    invalid_samples.append((ns, gt, sp))

# ── Multi-Tau Eval ─────────────────────────
print(f"| Threshold | Recall (Valid) | Rejection (Invalid) | Hallucination Blocked |")
print(f"|-----------|----------------|---------------------|-----------------------|")

for tau in [0.21, 0.22, 0.23, 0.24, 0.25]:
    v_passed = sum(1 for s in valid_scores if s > tau)
    
    i_rejected = 0; h_blocked = 0; h_total = 0
    for ns, gtype, sp in invalid_samples:
        passed = (ns > tau) if sp else False
        if not passed: i_rejected += 1
        
        if gtype == "hallucination":
            h_total += 1
            if not passed: h_blocked += 1
            
    print(f"| {tau:<9} | {v_passed/len(unique_valid)*100:.1f}% | {i_rejected/len(invalid_samples)*100:.1f}% | {h_blocked/h_total*100:.1f}% |")
