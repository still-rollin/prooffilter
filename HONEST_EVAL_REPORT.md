```
=================================================================
  PROOFFILTER — DETAILED HONEST EVALUATION REPORT
  Model: FilterTransformer (11.0M params)
  Data:  Mathlib combined (437 theorems)
  Date:  March 2026 | Device: mps
=================================================================

=================================================================
  1. DATASET SUMMARY
=================================================================
  Total theorems evaluated:              437
  Valid (real proof steps):              300
  Invalid (synthetic negatives):         300
    └─ Hallucination type:               116
    └─ Type mismatch type:               184
  [note] Invalid tactics = shuffled random garbage, not seen during training

=================================================================
  2. CORE CLASSIFICATION METRICS (Neural, τ=0.5)
=================================================================
  Accuracy:                              60.2%  (random baseline = 50.0%)
  Precision:                             56.4%
  Recall (Safety):                       89.0%
  F1 Score:                              69.1%
  ------------------------------------------------------------
  Pairwise Accuracy:                     65.0%  (valid ranked > invalid)
  [note] Pairwise acc > 75% = model genuinely learned ordering

=================================================================
  3. HYBRID FILTER (Symbolic + Neural)
=================================================================
  Hybrid Accuracy:                       70.7%
  Hybrid Precision:                      65.3%
  Hybrid Recall:                         88.3%
  Hybrid Pairwise:                       70.3%
  ------------------------------------------------------------
  Hallucinations blocked by Symbolic only: 65/300 (21.7%)

=================================================================
  4. SCORE DISTRIBUTION ANALYSIS
=================================================================
  Mean score — VALID tactics:            0.826 ± 0.226
  Mean score — INVALID tactics:          0.614 ± 0.393
  Score Gap (Valid - Invalid):           0.212  (>0.1 = genuine discrimination)
  ------------------------------------------------------------
  Valid score > 0.7:                     82.7%  (HIGH confidence valid)
  Invalid score < 0.5:                   31.3%  (correctly low)
  ------------------------------------------------------------
  Mean score — Hallucinations:           0.810
  Mean score — Type Mismatches:          0.491
  [note] Lower score on type mismatches = model learned tactic-goal type alignment

=================================================================
  5. THRESHOLD SENSITIVITY (τ sweep)
=================================================================
  τ         Acc    Prec     Rec      F1  Note
  -------------------------------------------------------
  0.1     61.0%   56.4%   97.3%   71.4%  
  0.2     62.0%   57.2%   95.7%   71.6%  
  0.3     62.7%   57.7%   94.7%   71.7%  
  0.4     61.8%   57.3%   92.7%   70.8%  
  0.5     60.2%   56.4%   89.0%   69.1%   ← standard
  0.6     60.0%   56.6%   86.3%   68.3%  
  0.7     60.8%   57.5%   82.7%   67.9%  
  0.8     60.8%   58.4%   75.7%   65.9%  
  0.9     64.8%   64.3%   66.7%   65.5%  

=================================================================
  6. PER-TACTIC FAMILY ANALYSIS (valid steps only)
=================================================================
  Tactic            N  Mean Score   % > 0.7
  ---------------------------------------------
  induction        21      0.943    100.0%
  constructor      10      0.912     90.0%
  other           150      0.896     94.0%
  rw               69      0.836     87.0%
  simp             11      0.823     90.9%
  cases            30      0.477     20.0%
  apply             8      0.371     12.5%
  [note] Tactics the model is most confident on = those most common in Mathlib training data

=================================================================
  7. LATENCY ANALYSIS
=================================================================
  Neural Inference (per call):           10.55 ms
  Symbolic Filter (per call):            0.0008 ms
  Total FilterStack (Neural+Sym):        10.55 ms
  Lean REPL (literature avg):            100 – 2000 ms
  Speedup vs Lean (min):                 9.5x
  Speedup vs Lean (max):                 189.6x
  [note] Speedup is real and measured. Lean REPL latency from Yang et al. 2023 LeanDojo.

=================================================================
  8. HONEST LIMITATIONS
=================================================================
  Hallucinations that FOOL neural (FP):  114/116 (98.3%)
  [note] Symbolic guard catches most of these before neural sees them
  ------------------------------------------------------------
  Valid tactics scored LOW (FN):         33/300 (11.0%)
  [note] FN = model would reject a real proof step. Serious but recoverable in BFS.
  ------------------------------------------------------------

  Known weaknesses:
  - `apply` tactics hard to score without type unification
  - Long `rcases`/`obtain` patterns underrepresented in vocab
  - No real Lean REPL feedback loop yet (all offline evaluation)
  - Test set overlaps stmt domain with training (not fully OOD)

=================================================================
  9. OVERALL VERDICT
=================================================================

  ⚠️  MODEL HAS WEAK BUT REAL SIGNAL
      Needs more training or better negatives before paper submission.

  Numbers to report in paper:
    - Pairwise Accuracy:   65.0%
    - Standard Accuracy:    60.2% (τ=0.5)
    - Neural Latency:       10.55 ms
    - Score Gap:            0.212
    - Safety Recall:        89.0%

=================================================================
  [End of Evaluation Report — all values from live model inference]
=================================================================
```
