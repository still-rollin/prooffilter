import json, random, torch, re
from prooffilter.fast_symbolic_filter import fast_symbolic_filter
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

# ── Load Components ────────────────────────────────────────────────────────
print("Loading Hybrid Filter Components...")
with open("models/lightweight_vocab.json") as f:
    vocab = json.load(f)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = LightweightFilterTransformer(vocab_size=len(vocab), embed_dim=128, num_heads=4, num_layers=2).to(device)

try:
    sd = torch.load("models/lightweight_dual_encoder_kfold_contrastive.pth", map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=False)
except:
    print("Warning: Model weights mismatch or not found. Testing with current state.")

model.eval()
encoder = DataEncoder(vocab, max_seq=128)

def neural_score(state_str, tactic):
    inp, seg = encoder.encode(state_str, tactic)
    inp, seg = inp.to(device), seg.to(device)
    with torch.no_grad():
        return torch.sigmoid(model(inp, seg)).item()

def hybrid_filter(state, tactic, tau=0.5):
    # 1. Symbolic
    passed, reason = fast_symbolic_filter(state, tactic)
    if not passed:
        return False, 0.0, f"SYM_BLOCK({reason})"
    
    # 2. Neural
    score = neural_score(state, tactic)
    if score > tau:
        return True, score, "PASS"
    else:
        return False, score, "NEURAL_BLOCK"

# ── Data Loading (N=1000+) ─────────────────────────────────────────────────
print("Preparing dataset...")
all_data = []
for file in ["data/mathlib_dataset_combined.json", "data/mathlib_dataset_final.json", "data/all_theorems_final.json", "data/algebra_dataset_clean.json"]:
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
    if not tac: continue
    valid_samples.append((stmt, str(tac)))

unique_valid = list({(s, t) for s, t in valid_samples})
random.seed(42)
random.shuffle(unique_valid)
unique_valid = unique_valid[:1000]

# ── Advanced Garbage Generators ───────────────────────────────────────────
GARBAGE_TEMPLATES = [
    ("rw [h_nonexistent_99]",   "hallucination_rw"),
    ("apply fake_lemma_xyz",    "hallucination_apply"),
    ("exact h_gone",            "hallucination_exact"),
    ("simp [h_fake]",           "hallucination_simp"),
    ("left",                    "type_mismatch_or"),
    ("constructor",             "type_mismatch_constructor"),
    ("rw []",                   "syntax_empty_brackets")
]

def generate_incorrect_tactic(stmt, gold_tac):
    if random.random() < 0.4:
        return random.choice(GARBAGE_TEMPLATES)
    
    tokens = gold_tac.replace('[',' ').replace(']',' ').split()
    if not tokens: return "rw []", "syntax_empty_brackets"
    
    mutation_type = random.choice(["duplicate_token", "truncate_at", "insert_junk_math", "mutate_ident"])
    if mutation_type == "duplicate_token":
        idx = random.randint(0, len(tokens)-1)
        tokens.insert(idx, tokens[idx])
        return " ".join(tokens), "mutation_duplicate_token"
    elif mutation_type == "truncate_at":
        if "at" in tokens:
            idx = tokens.index("at")
            return " ".join(tokens[:idx+1]), "mutation_trailing_at"
        return gold_tac + " at", "mutation_trailing_at"
    elif mutation_type == "insert_junk_math":
        idx = random.randint(0, len(tokens)-1)
        tokens[idx] += "@#"
        return " ".join(tokens), "mutation_junk_math"
    elif mutation_type == "mutate_ident":
        if len(tokens) > 1:
            tokens[1] = "h_" + str(random.randint(100, 999))
            return " ".join(tokens), "mutation_hallucinated_ident"
    return "apply fake_lemma", "hallucination_apply"

invalid_samples = []
for stmt, gold in unique_valid:
    bad_tac, bad_type = generate_incorrect_tactic(stmt, gold)
    invalid_samples.append((stmt, bad_tac, bad_type))

# ── Evaluation ────────────────────────────────────────────────────────────
print(f"Starting Hybrid Evaluation on {len(unique_valid)} samples...")

v_passed = 0
v_reasons = {}

for stmt, tac in unique_valid:
    passed, score, reason = hybrid_filter(stmt, tac)
    if passed:
        v_passed += 1
    else:
        v_reasons[reason] = v_reasons.get(reason, 0) + 1

i_rejected = 0
rej_by_type = {}
total_by_type = {}

for stmt, tac, gtype in invalid_samples:
    total_by_type[gtype] = total_by_type.get(gtype, 0) + 1
    passed, score, reason = hybrid_filter(stmt, tac)
    if not passed:
        i_rejected += 1
        rej_by_type[gtype] = rej_by_type.get(gtype, 0) + 1
    elif gtype not in rej_by_type:
        rej_by_type[gtype] = 0

print("\n" + "="*60)
print("  LARGE SCALE HYBRID FILTER TEST (N=1000)")
print("="*60)
print(f"VALID TACTICS (Recall)")
print(f"  Passed:   {v_passed}/{len(unique_valid)} ({(v_passed/len(unique_valid))*100:.1f}%)")
print(f"  Rejection reasons: {v_reasons}")

print("\nINVALID TACTICS (Security)")
print(f"  Rejected: {i_rejected}/{len(invalid_samples)} ({(i_rejected/len(invalid_samples))*100:.1f}%)")

print("\nRejection Breakdown by Garbage Type:")
for t in sorted(total_by_type.keys()):
    count = total_by_type[t]
    rej = rej_by_type.get(t, 0)
    print(f"  {t:<30} {rej}/{count} ({(rej/count)*100:.0f}%)")
