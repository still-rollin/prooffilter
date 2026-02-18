import json
import time
import numpy as np
import os
from sklearn.neural_network import MLPClassifier
from train_filter import load_data, featurize
from pantograph.server import Server

# --- CONFIGURATION ---
NUM_INFERENCE_TRIALS = 1000
NUM_VERIFICATION_TRIALS = 50
PROJECT_NAME = "verification_temp"

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def main():
    setup_project()
    print("Loading data and training model for benchmarking...")
    data = load_data("dataset_mutation.jsonl")
    X_train = np.array([featurize(e, "all") for e in data])
    y_train = np.array([e["label"] for e in data])
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Prepare a candidate for benchmarking
    # ∀ n m : Nat, n + m = m + n
    stmt = "∀ n m : Nat, n + m = m + n"
    tacs = ["intros", "simp [Nat.add_comm]"]
    entry = {
        "raw_tactics": tacs,
        "tokenized_tactics": ["intro", "simp"] # Simplified for speed
    }
    feat = np.array([featurize(entry, "all")])

    print(f"\n--- BENCHMARK: GATEKEEPER (MLP) x {NUM_INFERENCE_TRIALS} ---")
    start_cpu = time.perf_counter()
    for _ in range(NUM_INFERENCE_TRIALS):
        _ = model.predict_proba(feat)
    end_cpu = time.perf_counter()
    
    cpu_total = end_cpu - start_cpu
    cpu_per_proof = cpu_total / NUM_INFERENCE_TRIALS
    print(f"Total time: {cpu_total:.4f}s")
    print(f"Average time per proof: {cpu_per_proof*1000:.4f} ms")
    print(f"Throughput: {1/cpu_per_proof:.2f} proofs/sec")

    print(f"\n--- BENCHMARK: FORMAL VERIFIER (LEAN 4) x {NUM_VERIFICATION_TRIALS} ---")
    # We include server startup/shutdown or just per-proof? 
    # Usually we want the per-proof cost in a running server.
    server = Server(project_path=PROJECT_NAME)
    
    start_lean = time.perf_counter()
    for _ in range(NUM_VERIFICATION_TRIALS):
        try:
            state = server.goal_start(stmt)
            for tac in tacs:
                state = server.goal_tactic(state, tac)
        except:
            pass
    end_lean = time.perf_counter()
    server._close()

    lean_total = end_lean - start_lean
    lean_per_proof = lean_total / NUM_VERIFICATION_TRIALS
    print(f"Total time: {lean_total:.4f}s")
    print(f"Average time per proof: {lean_per_proof*1000:.4f} ms")
    print(f"Throughput: {1/lean_per_proof:.2f} proofs/sec")

    print("\n--- EFFICIENCY COMPARISON ---")
    speedup = lean_per_proof / cpu_per_proof
    print(f"Gatekeeper Speed-up: {speedup:,.0f}x")
    
    # Cost to skip 70% junk
    # If we have 10,000 proofs, and 7,000 are junk
    print(f"\nScenario: Filtering 10,000 candidate proofs (70% junk)")
    lean_only_time = 10000 * lean_per_proof
    hybrid_time = (10000 * cpu_per_proof) + (3000 * lean_per_proof)
    print(f"Time (Formal Only): {lean_only_time:.2f}s")
    print(f"Time (Hybrid Gatekeeper): {hybrid_time:.2f}s")
    print(f"Total Time Saved: {lean_only_time - hybrid_time:.2f}s ({((lean_only_time - hybrid_time)/lean_only_time)*100:.1f}%)")

if __name__ == "__main__":
    main()
