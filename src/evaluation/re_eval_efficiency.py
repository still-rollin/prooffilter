import joblib
import time
import numpy as np
import os
from re_eval_core import featurize
from pantograph.server import Server

NUM_INFERENCE_TRIALS = 3000
NUM_VERIFICATION_TRIALS = 100
PROJECT_NAME = "verification_lite"
MODEL_PATH = "gatekeeper_model_expanded.pkl"

def main():
    model = joblib.load(MODEL_PATH)
    stmt = "∀ n m : Nat, n + m = m + n"
    tacs = ["intros", "simp [Nat.add_comm]"]
    entry = {"raw_tactics": tacs, "tokenized_tactics": ["intro", "simp"]}
    feat = np.array([featurize(entry)])

    print(f"\n--- BENCHMARK: EXPANDED GATEKEEPER x {NUM_INFERENCE_TRIALS} ---")
    start_cpu = time.perf_counter()
    for _ in range(NUM_INFERENCE_TRIALS):
        _ = model.predict_proba(feat)
    cpu_per_proof = (time.perf_counter() - start_cpu) / NUM_INFERENCE_TRIALS
    print(f"Avg Latency: {cpu_per_proof*1000:.4f} ms | Throughput: {1/cpu_per_proof:,.0f} proofs/sec")

    print(f"\n--- BENCHMARK: LEAN 4 VERIFIER x {NUM_VERIFICATION_TRIALS} ---")
    server = Server(project_path=PROJECT_NAME)
    start_lean = time.perf_counter()
    for _ in range(NUM_VERIFICATION_TRIALS):
        try:
            state = server.goal_start(stmt)
            for tac in tacs: state = server.goal_tactic(state, tac)
        except: pass
    lean_per_proof = (time.perf_counter() - start_lean) / NUM_VERIFICATION_TRIALS
    server._close()
    print(f"Avg Latency: {lean_per_proof*1000:.4f} ms | Throughput: {1/lean_per_proof:,.0f} proofs/sec")

    print(f"\nSpeed-up: {lean_per_proof / cpu_per_proof:,.0f}x")
    lean_only = 10000 * lean_per_proof
    hybrid = (10000 * cpu_per_proof) + (1000 * lean_per_proof) # Filtering 90% as achieved in Scale tests
    print(f"Time Saved (10k proofs, 90% filtered): {lean_only - hybrid:.2f}s ({((lean_only - hybrid)/lean_only)*100:.1f}%)")

if __name__ == "__main__":
    main()
