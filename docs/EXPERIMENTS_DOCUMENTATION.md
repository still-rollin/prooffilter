# State-Aware Proof Filtering: Experiments & Architecture

## 1. Objective
To develop a robust **Proof Filtering Model** for Lean 4 that can distinguish between valid and invalid tactic applications during proof search.
*   **Goal:** Filter out >50% of invalid tactics while retaining >99% of valid ones.
*   **Core Challenge:** "Invalid" tactics often have perfect syntax (e.g., `ring`) but are logically irrelevant to the goal (e.g., `goal: a < b`).

---

## 2. Datasets
We constructed and validated the following datasets:

### A. **Mathlib Massive (`mathlib_massive_all.json`)**
*   **Source:** Extracted from LeanDojo's cache of Mathlib.
*   **Size:** 64,034 Theorems.
*   **Volume:** ~303,870 valid proof steps (State + Tactic pairs).
*   **Status:** UTF-8 cleaned, verified for Unicode integrity.
*   **Usage:** Primary training source for the massive model.

### B. **MiniF2F (`minif2f_formatted.json`)**
*   **Source:** Standard benchmark for math reasoning.
*   **Usage:** Held-out evaluation set (future work equivalent).
*   **Characteristics:** Contains tricky sequences and non-standard lemmas compared to Mathlib.

---

# ProofFilter Project History

## [NEW] ProofFilter V2 (Standard Lab Rebuild)
As of March 2026, the project has been pivoted to a rigorous neural-symbolic methodology to ensure research ethics and validity for publication.

### Key Methodology Changes:
- **Step-Level Training:** Reconstructed dataset from Mathlib to train on `(State_Before, Single_Tactic)` pairs rather than full proof sequences.
- **Tri-Modal Negatives:** Implemented hard-negative sampling including identifier hallucinations, in-proof distractors, and cross-domain tactics.
- **Architecture:** Transitioned to a Siamese Transformer Encoder with explicit `[SEP]` boundaries for state-tactic alignment.
- **Evaluation:** Shifted to a compute-budget-bound solve rate metric using the Pantograph API.

---

## [OLD/DEPRECATED] ProofFilter V1
Previous experiments focused on sequence-level styles and simulated benchmarks. Those results have been archived/deleted due to methodological flaws and lack of state-awareness.

We conducted a rigorous scientific process to determine the optimal architecture.

### **Experiment 1: Syntax-Only Filtering (LSTM)**
*   **Hypothesis:** Can a model detect invalid tactics looking *only* at the tactic text?
*   **Setup:** LSTM model trained to distinguish Valid Tactics vs Corrupted Tactics.
*   **Result:** **FAILURE**.
    *   Accuracy: ~51% (Random Guessing).
    *   **Why:** `simp` and `ring` look identical syntactically. Without seeing the Goal State, the model cannot know which one is correct.
*   **Conclusion:** **State-Awareness is mandatory.**

### **Experiment 2: State-Aware Filtering (Transformer)**
*   **Hypothesis:** Adding the Goal State will allow the model to learn semantic relevance.
*   **Setup:** Tiny Transformer (Input: `[CLS] Goal [SEP] Tactic`). Trained on 2,000 samples.
*   **Result:** **SUCCESS**.
    *   Accuracy: **67%** (vs 51% baseline).
    *   Recall: **72%**.
*   **Conclusion:** The model successfully learns to match tactics to goals.

### **Experiment 3: Scaling Law (Data Size)**
*   **Hypothesis:** Accuracy will improve log-linearly with data size.
*   **Setup:** Trained separate models on 2k, 5k, and 10k samples.
*   **Results:**
    *   2k Samples: **60.2%** Acc.
    *   5k Samples: **72.7%** Acc.
    *   10k Samples: **75.6%** Acc.
*   **Conclusion:** We are on a steep learning curve. Training on the full 300k+ dataset should yield >85% accuracy.

### **Experiment 4: Vocabulary Scaling**
*   **Hypothesis:** Larger vocabulary helps generalize to rare lemmas.
*   **Setup:** Compared Vocab sizes 2k vs 10k vs 30k on fixed data.
*   **Results:**
    *   2k Vocab: 70.3% Acc.
    *   10k Vocab: 72.2% Acc.
    *   30k Vocab: 71.5% Acc (Saturated on small data).
*   **Conclusion:** 10k is sufficient for small data, but **30k is strictly safer** for the massive run (to avoid `<UNK>`).

### **Experiment 5: Symbolic Pre-Filtering (Safety Layer)**
*   **Hypothesis:** Simple rules can catch "Hallucinations" (e.g., using a variable `h` that doesn't exist).
*   **Setup:** Logic Check: If tactic is `rw [h]`, is `h` in Goal State?
*   **Result:**
    *   **Safety (Valid Recall):** 99.4% (Only 0.6% false positives).
    *   **Filtration:** 100% of Context Hallucinations caught.
*   **Conclusion:** Implement as a **Deterministic Pre-Filter** before the Neural Model.

### **Experiment 6: Pre-Flight Check (20k Samples)**
*   **Objective:** Validate system readiness before the massive 10-hour training run.
*   **Metrics:**
    *   **UNK Rate:** 3.3% (Healthy).
    *   **Truncation Rate:** 21.5% (Too High! Fixed by increasing SeqLen to 256).
    *   **Sanity Check:** Passed (Loss 0.16 on small subset).
    *   **Final Accuracy:** **74.5%** (Epoch 5).
*   **Threshold Analysis (at 74% Acc):**
    *   Threshold 0.50: Valid Recall **83%**, Invalid Rejection **64%**.
    *   Threshold 0.90: Valid Recall **27%** (Too strict).

---

## 4. Final Architecture: The "Insanely Good" Prover

Based on these results, we are building a **3-Stage Hybrid Filter**:

### **Stage 1: Syntax Anomaly Detector**
*   **Method:** Regex & Tokenizer checks.
*   **Catches:** Malformed parentheses, truncated strings, garbage tokens.
*   **Cost:** Near Zero.

### **Stage 2: Symbolic Context Check**
*   **Method:** Python Logic (`symbolic_filter_poc.py`).
*   **Rule:** If a tactic references a local hypothesis `h` (e.g., `rw [h]`), verify `h` exists in the local context.
*   **Performance:** 99.4% Safety / ~100% Hallucination Rejection.

### **Stage 3: Massive Neural Transformer**
*   **Method:** 4-Layer Transformer trained on 300k samples (`train_filter_transformer_massive.py`).
*   **Input:** `Goal State` (max 256 tokens) + `Tactic` (max 64 tokens).
*   **Vocab:** 30,000 subwords.
*   **Role:** Fuzzy Logic (e.g., "Is `linarith` the right tool for this inequality?").

---

## 5. Next Steps
1.  **Launch Massive Training:** Run `train_filter_transformer_massive.py` (Est time: 4 hours).
2.  **Integrate:** Plug `model_transformer_massive.pth` into the PABFS Search Loop.
3.  **Profit:** Achieve State-of-the-Art proof search efficiency.
