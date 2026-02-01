# Mathlib Dataset Extraction - Summary

## 🎯 Final Result: **850 Unique Theorems**

Successfully extracted theorems from 8 different areas of Mathlib, exceeding the 500+ target!

---

## 📊 Dataset Breakdown

| Area | Raw Theorems | Description |
|:-----|:-------------|:------------|
| **Combinatorics** | 510 | Graph theory, counting, permutations |
| **Algebra** | 408 | Groups, rings, fields, modules |
| **Data/Nat** | 107 | Natural number arithmetic |
| **Data/Fin** | 95 | Finite types, modular arithmetic |
| **Data/List** | 51 | List operations and properties |
| **Data/Bool** | 43 | Boolean logic |
| **Data/Int** | 29 | Integer arithmetic |
| **Logic** | 25 | Propositional logic, quantifiers |
| **TOTAL** | **1,268** | (before deduplication) |
| **UNIQUE** | **850** | (final dataset) |

---

## 📁 Key Files

### Source Data
- `mathlib_dataset_final.json` - **The main dataset** (850 theorems with gold proofs)

### Individual Extractions
- `algebra_theorems_source.json` - Algebra theorems
- `combinatorics_theorems.json` - Combinatorics theorems  
- `data_nat_theorems.json` - Natural number theorems
- `data_list_theorems.json` - List theorems
- `data_int_theorems.json` - Integer theorems
- `data_fin_theorems.json` - Finite type theorems
- `data_bool_theorems.json` - Boolean theorems
- `logic_theorems_raw.json` - Logic theorems

### Generation Scripts
- `generate_data_mathlib_850.py` - **Run this to generate mutations**
- `extract_from_source.py` - Original Algebra extraction script
- `extract_data_areas.py` - Data/* extraction script
- `extract_more_areas.py` - Additional areas extraction
- `create_final_dataset.py` - Final combination script

---

## 🚀 How to Generate Training Data

Run the mutation generation script:

```bash
python3 generate_data_mathlib_850.py
```

This will:
1. Load all 850 theorems from `mathlib_dataset_final.json`
2. Verify each gold proof using Pantograph
3. Generate mutations (delete, swap, replace, truncate)
4. Save to `dataset_mutation_mathlib_850.jsonl`

**Expected output:** ~17,000 samples (850 theorems × 20 mutations each)

---

## 📈 Statistics

### Theorem Characteristics
- **Tactic count range:** 1-7 tactics per proof
- **Average tactics:** 1.8 per theorem
- **Format:** All theorems have explicit variable bindings (`∀ (x : T)`)

### Sample Theorems

```lean
theorem mul_inv_left_le (hb : 0 ≤ b) : a * (a⁻¹ * b) ≤ b
  Proof: ["rw [mul_inv_cancel_left₀]", "exact hb"]

theorem sym2_eq_nil_iff {xs : List α} : xs.sym2 = [] ↔ xs = []
  Proof: ["simp [sym2]", "cases xs <;> simp"]

theorem apply_natAbs_eq (x : ℤ) : abv (natAbs x) = abv x
  Proof: ["cases x <;> simp", "rfl"]
```

---

## ⚙️ Extraction Method

**Direct Source Parsing** (not LeanDojo tracing):
1. ✅ Scanned all `.lean` files in target directories
2. ✅ Used regex to extract `theorem ... := by <tactics>`
3. ✅ Cleaned and split tactic sequences
4. ✅ Applied heuristic filtering for self-contained theorems
5. ✅ Deduplicated by theorem name

**Why this worked:**
- ⚡ **Instant** (no compilation needed)
- 🎯 **Targeted** (specific areas only)
- 📦 **Portable** (works with cached Mathlib)

---

## 🎓 Areas Covered

### Easy (Self-contained)
- ✅ Data/Nat, Data/Int, Data/List, Data/Bool, Data/Fin
- Simple types, minimal dependencies

### Medium (Typeclass context)
- ✅ Algebra (Groups, Rings, Monoids)
- ✅ Logic (Propositional, Quantifiers)

### Complex (Rich structure)
- ✅ Combinatorics (Graphs, Counting)

---

## 🔧 Next Steps

1. **Run mutation generation:**
   ```bash
   python3 generate_data_mathlib_850.py
   ```

2. **Train your filter model:**
   ```bash
   python3 train_filter.py --data dataset_mutation_mathlib_850.jsonl
   ```

3. **Evaluate:**
   - Check gold proof verification rate
   - Analyze mutation distribution
   - Measure filter accuracy

---

## 📝 Notes

- **Environment:** Uses cached Mathlib at `~/.cache/lean_dojo/.../mathlib4_d`
- **Pantograph:** Points to same cache for verification
- **Parallelization:** 4 workers by default (adjust `NUM_WORKERS` in script)
- **Mutations:** 5 attempts per operation type (delete/swap/replace/truncate)

---

**Created:** 2026-02-01  
**Total extraction time:** ~2 minutes  
**Dataset size:** 850 theorems (70% larger than 500 target!)
