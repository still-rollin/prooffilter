import torch, time, json, subprocess, os
from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder
from prooffilter.fast_symbolic_filter import fast_symbolic_filter

# CONFIG
MODEL_FILE = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def benchmark_latency():
    with open(VOCAB_FILE) as f: vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device, weights_only=True))
    model.eval()

    state = "n : ℕ\nhn : n = 0\n⊢ n + 1 = 1"
    tactic = "rw [hn]"
    
    # 🧪 TEST 1: SYMBOLIC FILTER LATENCY
    start_s = time.time()
    for _ in range(100): fast_symbolic_filter(state, tactic)
    lat_s = (time.time() - start_s) / 100 * 1000 # ms
    
    # 🧪 TEST 2: NEURAL FILTER LATENCY
    ids, seg = encoder.encode(state, tactic)
    # Warmup
    for _ in range(10): model(ids.to(device), seg.to(device))
    
    start_n = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model(ids.to(device), seg.to(device))
    lat_n = (time.time() - start_n) / 100 * 1000 # ms

    # 🧪 TEST 3: LEAN COMPILER LATENCY (The Heavy Lifter)
    # Generate a dummy lean file to compile
    with open("temp_bench.lean", "w") as f:
        f.write("def dummy : 1 + 1 = 2 := rfl")
    
    start_l = time.time()
    for _ in range(10):
        subprocess.run(["lean", "temp_bench.lean"], capture_output=True)
    lat_l = (time.time() - start_l) / 10 * 1000 # ms
    
    print("🏎️ LATENCY COMPARISON (Per Tactic)")
    print("-" * 50)
    print(f"🛡️ Symbolic Filter:   {lat_s:.4f} ms")
    print(f"🧠 Neural Filter:     {lat_n:.4f} ms")
    print(f"🔗 Total ProofFilter: {lat_s + lat_n:.4f} ms")
    print(f"🔩 Lean Compiler:    {lat_l:.4f} ms")
    print("-" * 50)
    
    ratio = lat_l / (lat_s + lat_n)
    print(f"📊 VERDICT: ProofFilter is {ratio:.1f}x FASTER than Lean Compiler calls.")
    print(f"💡 That means for every 1 Lean call we save, we buy {int(ratio)} filter inferences!")

if __name__ == "__main__":
    benchmark_latency()
