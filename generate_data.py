import json
import os
import random
import time
import concurrent.futures
from typing import List, Dict, Any, Set, Tuple
from tqdm import tqdm
from pantograph.server import Server

# --- CONFIGURATION ---
NUM_WORKERS = 4
ATTEMPTS_PER_OP = 50 
MAX_STEPS = 50
PROJECT_NAME = "structural_data_lib"

# --- THEOREM DEFINITIONS (Curated Groups A-G: ~75 Theorems) ---
THEOREMS = [
    # Group A: Nat arithmetic
    {"name": "Nat.add_comm", "stmt": "∀ n m : Nat, n + m = m + n", "gold": ["intros", "simp [Nat.add_comm]"]},
    {"name": "Nat.add_assoc", "stmt": "∀ n m k : Nat, (n + m) + k = n + (m + k)", "gold": ["intros", "simp [Nat.add_assoc]"]},
    {"name": "Nat.add_left_comm", "stmt": "∀ n m k : Nat, n + (m + k) = m + (n + k)", "gold": ["intros", "simp [Nat.add_left_comm]"]},
    {"name": "Nat.zero_add", "stmt": "∀ n : Nat, 0 + n = n", "gold": ["intros", "simp"]},
    {"name": "Nat.add_zero", "stmt": "∀ n : Nat, n + 0 = n", "gold": ["intros", "simp"]},
    {"name": "Nat.succ_add", "stmt": "∀ n m : Nat, Nat.succ n + m = Nat.succ (n + m)", "gold": ["intros", "simp [Nat.succ_add]"]},
    {"name": "Nat.add_succ", "stmt": "∀ n m : Nat, n + Nat.succ m = Nat.succ (n + m)", "gold": ["intros", "simp [Nat.add_succ]"]},
    {"name": "Nat.mul_comm", "stmt": "∀ n m : Nat, n * m = m * n", "gold": ["intros", "simp [Nat.mul_comm]"]},
    {"name": "Nat.mul_assoc", "stmt": "∀ n m k : Nat, (n * m) * k = n * (m * k)", "gold": ["intros", "simp [Nat.mul_assoc]"]},
    {"name": "Nat.mul_left_comm", "stmt": "∀ n m k : Nat, n * (m * k) = m * (n * k)", "gold": ["intros", "simp [Nat.mul_left_comm]"]},
    {"name": "Nat.zero_mul", "stmt": "∀ n : Nat, 0 * n = 0", "gold": ["intros", "simp"]},
    {"name": "Nat.mul_zero", "stmt": "∀ n : Nat, n * 0 = 0", "gold": ["intros", "simp"]},
    {"name": "Nat.one_mul", "stmt": "∀ n : Nat, 1 * n = n", "gold": ["intros", "simp"]},
    {"name": "Nat.mul_one", "stmt": "∀ n : Nat, n * 1 = n", "gold": ["intros", "simp"]},
    {"name": "Nat.succ_mul", "stmt": "∀ n m : Nat, Nat.succ n * m = n * m + m", "gold": ["intros", "simp [Nat.succ_mul]"]},
    {"name": "Nat.succ_eq_add_one", "stmt": "∀ (n : Nat), Nat.succ n = n + 1", "gold": ["intros", "rfl"]},

    # Group B: Equality
    {"name": "Eq.refl", "stmt": "∀ (α : Type) (a : α), a = a", "gold": ["intros", "rfl"]},
    {"name": "Eq.symm", "stmt": "∀ (α : Type) (a b : α), a = b → b = a", "gold": ["intros", "rw [‹a = b›]"]},
    {"name": "Eq.trans", "stmt": "∀ (α : Type) (a b c : α), a = b → b = c → a = c", "gold": ["intros", "rw [‹a = b›]", "rw [‹b = c›]"]},
    {"name": "congrArg", "stmt": "∀ (α β : Type) (f : α → β) (a b : α), a = b → f a = f b", "gold": ["intros", "rw [‹a = b›]"]},
    {"name": "congrFun", "stmt": "∀ (α β : Type) (f g : α → β) (a : α), f = g → f a = g a", "gold": ["intros", "rw [‹f = g›]"]},
    {"name": "Eq.subst", "stmt": "∀ (α : Type) (p : α → Prop) (a b : α), a = b → p a → p b", "gold": ["intros", "subst ‹a = b›", "assumption"]},

    # Group C: Logic
    {"name": "and_comm", "stmt": "∀ P Q : Prop, P ∧ Q ↔ Q ∧ P", "gold": ["intros", "constructor", "intro h", "cases h", "constructor", "assumption", "assumption", "intro h", "cases h", "constructor", "assumption", "assumption"]},
    {"name": "and_assoc", "stmt": "∀ P Q R : Prop, (P ∧ Q) ∧ R ↔ P ∧ (Q ∧ R)", "gold": ["intros", "constructor", "intro h", "repeat (cases h)", "repeat (constructor)", "repeat assumption", "intro h", "repeat (cases h)", "repeat (constructor)", "repeat assumption"]},
    {"name": "or_comm", "stmt": "∀ P Q : Prop, P ∨ Q ↔ Q ∨ P", "gold": ["intros", "constructor", "intro h", "cases h", "right", "assumption", "left", "assumption", "intro h", "cases h", "right", "assumption", "left", "assumption"]},
    {"name": "and_self", "stmt": "∀ P : Prop, P ∧ P ↔ P", "gold": ["intros", "constructor", "intro h", "cases h", "assumption", "intro h", "constructor", "assumption", "assumption"]},
    {"name": "or_self", "stmt": "∀ P : Prop, P ∨ P ↔ P", "gold": ["intros", "constructor", "intro h", "cases h", "assumption", "assumption", "intro h", "left", "assumption"]},
    {"name": "and_true", "stmt": "∀ P : Prop, P ∧ True ↔ P", "gold": ["intros", "simp"]},
    {"name": "true_and", "stmt": "∀ P : Prop, True ∧ P ↔ P", "gold": ["intros", "simp"]},
    {"name": "and_false", "stmt": "∀ P : Prop, P ∧ False ↔ False", "gold": ["intros", "simp"]},
    {"name": "false_and", "stmt": "∀ P : Prop, False ∧ P ↔ False", "gold": ["intros", "simp"]},
    {"name": "or_true", "stmt": "∀ P : Prop, P ∨ True ↔ True", "gold": ["intros", "simp"]},
    {"name": "true_or", "stmt": "∀ P : Prop, True ∨ P ↔ True", "gold": ["intros", "simp"]},
    {"name": "imp_and", "stmt": "∀ P Q R : Prop, (P → Q ∧ R) ↔ (P → Q) ∧ (P → R)", "gold": ["intros", "constructor", "intro h; constructor; intro hp; exact (h hp).left; intro hp; exact (h hp).right", "intro h; intro hp; constructor; exact h.left hp; exact h.right hp"]},

    # Group D: Implication / Quantifiers
    {"name": "imp_self", "stmt": "∀ P : Prop, P → P", "gold": ["intros", "assumption"]},
    {"name": "imp_true", "stmt": "∀ P : Prop, P → True", "gold": ["intros", "trivial"]},
    {"name": "false_imp", "stmt": "∀ P : Prop, False → P", "gold": ["intros", "cases ‹False›"]},
    {"name": "forall_and", "stmt": "∀ (α : Type) (p q : α → Prop), (∀ x, p x ∧ q x) ↔ (∀ x, p x) ∧ (∀ x, q x)", "gold": ["intros", "constructor", "intros", "constructor", "intros", "specialize ‹∀ x, p x ∧ q x› x", "cases ‹_ ∧ _›", "assumption", "intros", "specialize ‹∀ x, p x ∧ q x› x", "cases ‹_ ∧ _›", "assumption", "intros", "constructor", "cases ‹_ ∧ _›", "apply ‹∀ x, p x›", "apply ‹∀ x, q x›"]},

    # Group E: Lists
    {"name": "List.nil_append", "stmt": "∀ (α : Type) (as : List α), [] ++ as = as", "gold": ["intros", "simp"]},
    {"name": "List.append_nil", "stmt": "∀ (α : Type) (as : List α), as ++ [] = as", "gold": ["intros", "simp"]},
    {"name": "List.append_assoc", "stmt": "∀ (α : Type) (as bs cs : List α), (as ++ bs) ++ cs = as ++ (bs ++ cs)", "gold": ["intros", "simp [List.append_assoc]"]},
    {"name": "List.length_append", "stmt": "∀ (α : Type) (as bs : List α), (as ++ bs).length = as.length + bs.length", "gold": ["intros", "simp"]},
    {"name": "List.map_id", "stmt": "∀ (α : Type) (as : List α), as.map id = as", "gold": ["intros", "simp"]},
    {"name": "List.length_map", "stmt": "∀ (α β : Type) (f : α → β) (as : List α), (as.map f).length = as.length", "gold": ["intros", "simp"]},
    {"name": "List.reverse_reverse", "stmt": "∀ (α : Type) (as : List α), as.reverse.reverse = as", "gold": ["intros", "simp"]},
    {"name": "List.append_cons", "stmt": "∀ (α : Type) (a : α) (as bs : List α), (a :: as) ++ bs = a :: (as ++ bs)", "gold": ["intros", "rfl"]},
    {"name": "List.length_nil", "stmt": "∀ (α : Type), ([] : List α).length = 0", "gold": ["intros", "rfl"]},
    {"name": "List.length_cons", "stmt": "∀ (α : Type) (a : α) (as : List α), (a :: as).length = Nat.succ as.length", "gold": ["intros", "rfl"]},
    {"name": "List.reverse_nil", "stmt": "∀ (α : Type), ([] : List α).reverse = []", "gold": ["intros", "rfl"]},

    # Group F: Bool
    {"name": "Bool.and_comm", "stmt": "∀ a b : Bool, (a && b) = (b && a)", "gold": ["intros", "simp [Bool.and_comm]"]},
    {"name": "Bool.or_comm", "stmt": "∀ a b : Bool, (a || b) = (b || a)", "gold": ["intros", "simp [Bool.or_comm]"]},
    {"name": "Bool.and_assoc", "stmt": "∀ a b c : Bool, ((a && b) && c) = (a && (b && c))", "gold": ["intros", "simp [Bool.and_assoc]"]},
    {"name": "decide_true", "stmt": "∀ (P : Prop) [Decidable P], P → decide P = true", "gold": ["intros", "simp [‹P›]"]},
    {"name": "decide_false", "stmt": "∀ (P : Prop) [Decidable P], ¬P → decide P = false", "gold": ["intros", "simp [‹¬P›]"]},
    {"name": "Bool.true_and", "stmt": "∀ (a : Bool), (true && a) = a", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.or_true", "stmt": "∀ (a : Bool), (a || true) = true", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.true_or", "stmt": "∀ (a : Bool), (true || a) = true", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.or_false", "stmt": "∀ (a : Bool), (a || false) = a", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.false_or", "stmt": "∀ (a : Bool), (false || a) = a", "gold": ["intros", "cases a; rfl"]},

    # Group G: Decidability
    {"name": "decide_eq_true_eq", "stmt": "∀ (P : Prop) [Decidable P], decide P = true ↔ P", "gold": ["intros", "constructor; intro h; exact of_decide_eq_true h; intro h; exact decide_eq_true h"]},
    {"name": "decide_eq_false_eq", "stmt": "∀ (P : Prop) [Decidable P], decide P = false ↔ ¬P", "gold": ["intros", "constructor; intro h; exact of_decide_eq_false h; intro h; exact decide_eq_false h"]},
]

VOCAB = {"intro", "intros", "simp", "assumption", "cases", "constructor", "repeat", "rfl", "rw", "specialize", "apply", "left", "right", "trivial", "induction"}

def mutate_delete(gold: List[str]) -> List[str]:
    if len(gold) <= 1: return gold
    mut = list(gold)
    mut.pop(random.randrange(len(mut)))
    return mut

def mutate_replace(gold: List[str]) -> List[str]:
    if not gold: return ["simp"]
    mut = list(gold)
    idx = random.randrange(len(mut))
    mut[idx] = random.choice(list(VOCAB))
    return mut

def mutate_truncate(gold: List[str]) -> List[str]:
    if len(gold) <= 1: return gold[:1]
    return gold[:random.randint(1, len(gold) - 1)]

def mutate_swap(gold: List[str]) -> List[str]:
    if len(gold) < 2: return gold
    mut = list(gold)
    i1, i2 = random.sample(range(len(mut)), 2)
    mut[i1], mut[i2] = mut[i2], mut[i1]
    return mut

def execute_and_label(server: Server, proposition: str, tactics: List[str]) -> Dict:
    try:
        state = server.goal_start(proposition)
        success = False
        for tac in tactics[:MAX_STEPS]:
            try:
                state = server.goal_tactic(state, tac)
                if not state.goals:
                    success = True
                    break
            except Exception:
                return {"valid": False, "reason": "tactic_fail"}
        return {"valid": success, "reason": "done" if success else "goals left"}
    except Exception as e:
        return {"valid": False, "reason": f"init error: {str(e)}"}

def tokenize(tacs: List[str]) -> List[str]:
    ALIASES = {"rewrite": "rw", "intros": "intro", "repeat": "repeat"}
    tokens = []
    for t in tacs:
        head = t.strip().strip('()').split()[0].lower()
        head = ALIASES.get(head, head)
        tokens.append(head if head in VOCAB or head == "intro" else "UNK")
    return tokens

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\\nopen Lake DSL\\npackage {PROJECT_NAME} {{ }}\\n@[default_target]\\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/lean-toolchain", "w") as f:
        f.write("leanprover/lean4:v4.26.0\\n")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\\n")

def task(thm):
    server = Server(project_path=PROJECT_NAME)
    results = []
    seen_proofs: Set[Tuple[str, ...]] = set()

    # 1. Gold
    res = execute_and_label(server, thm["stmt"], thm["gold"])
    gold_record = {
        "theorem_name": thm["name"],
        "theorem_statement": thm["stmt"],
        "raw_tactics": thm["gold"],
        "tokenized_tactics": tokenize(thm["gold"]),
        "source": "gold",
        "mutation_type": "none",
        "label": 1 if res["valid"] else 0,
        "reason": res["reason"]
    }
    results.append(gold_record)
    seen_proofs.add(tuple(thm["gold"]))
    
    # 2. Mutations
    ops = [("delete", mutate_delete), ("replace", mutate_replace), ("truncate", mutate_truncate), ("swap", mutate_swap)]
    for op_name, op_func in ops:
        for _ in range(ATTEMPTS_PER_OP):
            mut_tacs = op_func(thm["gold"])
            tacs_tuple = tuple(mut_tacs)
            if tacs_tuple in seen_proofs:
                continue
            
            res = execute_and_label(server, thm["stmt"], mut_tacs)
            results.append({
                "theorem_name": thm["name"],
                "theorem_statement": thm["stmt"],
                "raw_tactics": mut_tacs,
                "tokenized_tactics": tokenize(mut_tacs),
                "source": "mutation",
                "mutation_type": op_name,
                "label": 1 if res["valid"] else 0,
                "reason": res["reason"]
            })
            seen_proofs.add(tacs_tuple)
    
    server._close()
    return results

def main():
    print("Setting up minimal Lean project...")
    setup_project()
    output_file = "dataset_mutation.jsonl"
    
    print(f"Generating UNIQUE data for {len(THEOREMS)} theorems...")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(task, thm): thm["name"] for thm in THEOREMS}
            
        with open(output_file, "w") as f:
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(THEOREMS)):
                try:
                    thm_results = future.result()
                    for entry in thm_results:
                        f.write(json.dumps(entry) + "\n")
                    f.flush()
                except Exception as e:
                    print(f"Error processing theorem: {str(e)}")

    print(f"Done! Dataset saved to {output_file}")

if __name__ == "__main__":
    main()
