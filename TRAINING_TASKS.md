# Training Tasks & Roadmap

This document outlines the specific technical tasks required to finalize and optimize the ProofFilter massive training run.

## Phase 1: Model Optimization
- [ ] **Multi-Head Attention Tuning:** Analyze attention heatmaps to verify if "Head 1" is correctly aligning `rw` arguments to goal hypotheses.
- [ ] **Context Window Expansion:** Validate if increasing `MAX_SEQ_LEN` from 512 to 1024 improves performance on complex induction proofs.
- [ ] **Layer Scaling:** Run comparison between the 4-layer base model and an 8-layer variant on the "Long Tail" lemma dataset.

## Phase 2: Data Engineering
- [ ] **Hard-Negative Mining:** Implement a strategy to swap tactics only within the same semantic cluster (e.g., swapping `rw` with `simp` but not `intro`) to force the model to learn subtle boundaries.
- [ ] **MiniF2F Fine-Tuning:** Create a domain-specific fine-tuning skip for competition-level algebra problems.
- [ ] **Unicode Integrity Check:** Verify that 100% of Mathlib symbols (e.g., `sum`, `𝓝`) are correctly mapped in the 30k vocabulary.

## Phase 3: Evaluation Metrics
- [ ] **Recall@Threshold Log:** Integrate a logger into `train_filter_transformer_massive.py` to track rejection rates at 90%, 95%, and 99% recall.
- [ ] **Search Tree Depth Benchmark:** Run a controlled comparison in the `verification/re_eval_search.py` script to measure actual proof time improvement.
- [ ] **False Negative Audit:** Manually review 100 rejected tactics to ensure the symbolic filter isn't over-filtering valid proof paths.

## Phase 4: Deployment
- [ ] **Inference Quantization:** Convert the final `.pth` model to ONNX or FP16 for faster execution during proof search.
- [ ] **Lean 4 Integration:** Finalize the bridge between the Python filter and the Lean 4 REPL for real-time proof suggestion filtering.
