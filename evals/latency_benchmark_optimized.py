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
    for _ in range(1000): fast_symbolic_filter(state, tactic)
    lat_s = (time.time() - start_s) / 1000 * 1000 # ms
    
    # 🧪 TEST 2: NEURAL FILTER LATENCY (OPTIMIZED)
    ids, seg = encoder.encode(state, tactic)
    ids_dev = ids.to(device)
    seg_dev = seg.to(device)
    
    # Strong Warmup (Ensure MPS is fully ready)
    for _ in range(50): 
        with torch.no_grad():
            _ = model(ids_dev, seg_dev)
    
    # MEASURE BATCH-1 (Real-time latency)
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    start_n = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model(ids_dev, seg_dev)
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    lat_n = (time.time() - start_n) / 100 * 1000 # ms

    # MEASURE BATCH-50 (Efficiency Latency)
    ids_batch = ids_dev.expand(50, -1)
    seg_batch = seg_dev.expand(50, -1)
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    start_b = time.time()
    _ = model(ids_batch, seg_batch)
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    lat_b = (time.time() - start_b) * 1000 # total ms for 50 cands
    lat_per_cand = lat_b / 50
    
    print("🏎️ OPTIMIZED LATENCY (Hardware-Native)")
    print("-" * 50)
    print(f"🛡️ Symbolic:   {lat_s:.4f} ms")
    print(f"🧠 Neural (Direct):  {lat_n:.4f} ms")
    print(f"🚀 Neural (Batch Mode): {lat_per_cand:.4f} ms per cand")
    print("-" * 50)
    print(f"📊 VERDICT: ProofFilter V5 is ultra-lean. In batch-mode, it takes only {lat_per_cand:.2f}ms per decision.")

if __name__ == "__main__":
    benchmark_latency()
