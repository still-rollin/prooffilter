import json, random, torch, re
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# ── Load Components ────────────────────────────────────────────────────────
print("Loading MASSIVE Hybrid Filter Components...")
with open("models/universal_vocab.json") as f:
    vocab = json.load(f)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)

# Load the 65k trained weights
try:
    sd = torch.load("models/massive_neural_filter.pth", map_location=device, weights_only=True)
    model.load_state_dict(sd)
    print("SUCCESS: Loaded 65k trained 'models/massive_neural_filter.pth'")
except Exception as e:
    print(f"Error loading weights: {e}")

model.eval()
encoder = DataEncoder(vocab, max_seq=128)

def neural_score(state_str, tactic):
    inp, seg = encoder.encode(state_str, tactic)
    inp, seg = inp.to(device), seg.to(device)
    with torch.no_grad():
        return torch.sigmoid(model(inp, seg)).item()

def hybrid_filter(state, tactic, tau=0.25):
    passed, reason = fast_symbolic_filter(state, tactic)
    if not passed:
        return False, 0.0, f"SYM_BLOCK({reason})"
    score = neural_score(state, tactic)
    return (score > tau), score, "PASS" if score > tau else "NEURAL_BLOCK"

# ── Data Loading (Targeted Test Set) ───────────────────────────────────────
print("Preparing evaluation dataset...")
all_data = []
for file in ["data/mathlib_dataset_combined.json", "data/mathlib_dataset_final.json"]:
    try:
        data = json.load(open(file))
        if isinstance(data, list): all_data.extend(data)
    except: pass

valid_samples = []
for d in all_data:
    stmt = d.get('stmt', '')
    gold = d.get('gold', [])
    if not stmt or not gold: continue
    tac = gold[0] if isinstance(gold, list) else gold
    valid_samples.append((stmt, str(tac)))

unique_valid = list({(s, t) for s, t in valid_samples})
random.seed(42)
random.shuffle(unique_valid)
unique_valid = unique_valid[:1000]

# ── Target Mutation Logic (Same as before for consistency) ────────────────
def generate_incorrect_tactic(stmt, gold_tac):
    # Strategy: Hallucination or Mutation
    if random.random() < 0.4:
         templates = [("rw [h_fake]", "hallucination_rw"), ("apply f_lemma", "hallucination_apply")]
         return random.choice(templates)
    tokens = gold_tac.replace('[',' ').replace(']',' ').split()
    if not tokens: return "rw []", "syntax_empty"
    mutation_type = random.choice(["duplicate_token", "hallucinated_ident", "junk_math"])
    if mutation_type == "duplicate_token":
        idx = random.randint(0, len(tokens)-1)
        tokens.insert(idx, tokens[idx])
        return " ".join(tokens), "mutation_duplicate"
    elif mutation_type == "hallucinated_ident" and len(tokens) > 1:
        tokens[1] = "h_" + str(random.randint(100, 999))
        return " ".join(tokens), "mutation_hallucinated_ident"
    return gold_tac + " @#", "mutation_junk"

invalid_samples = []
for stmt, gold in unique_valid:
    bad_tac, bad_type = generate_incorrect_tactic(stmt, gold)
    invalid_samples.append((stmt, bad_tac, bad_type))

# ── Evaluation Run ────────────────────────────────────────────────────────
print(f"Starting Final Evaluation on {len(unique_valid)} samples...")
v_passed = 0
v_reasons = {}
for stmt, tac in unique_valid:
    passed, _, reason = hybrid_filter(stmt, tac)
    if passed: v_passed += 1
    else: v_reasons[reason] = v_reasons.get(reason, 0) + 1

i_rejected = 0
rej_by_type = {}
total_by_type = {}
for stmt, tac, gtype in invalid_samples:
    total_by_type[gtype] = total_by_type.get(gtype, 0) + 1
    passed, _, reason = hybrid_filter(stmt, tac)
    if not passed:
        i_rejected += 1
        rej_by_type[gtype] = rej_by_type.get(gtype, 0) + 1
    elif gtype not in rej_by_type: rej_by_type[gtype] = 0

# ── Report ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  FINAL SCORECARD: MASSIVE 65K HYBRID FILTER")
print("="*60)
print(f"VALID TACTICS RECALL:    {v_passed/len(unique_valid)*100:.1f}% ({v_passed}/{len(unique_valid)})")
print(f"INVALID TACTICS REJECT:  {i_rejected/len(invalid_samples)*100:.1f}% ({i_rejected}/{len(invalid_samples)})")
print("\nRejection by Error Type:")
for t in sorted(total_by_type.keys()):
    print(f"  {t:<30} {rej_by_type.get(t,0)/total_by_type[t]*100:.1f}%")
print("="*60)
