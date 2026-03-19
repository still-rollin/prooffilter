import json
import os
from pantograph.server import Server

PROJECT_NAME = "verification_lite"

# Meticulously formatted statements for Core Lean 4
NEW_THEOREMS = [
    # --- Bool ---
    ("Bool.and_left_comm", "∀ (a b c : Bool), (a && (b && c)) = (b && (a && c))", ["intros", "cases a; cases b; cases c; rfl"]),
    ("Bool.or_assoc", "∀ (a b c : Bool), ((a || b) || c) = (a || (b || c))", ["intros", "cases a; cases b; cases c; rfl"]),
    ("Bool.and_true", "∀ (a : Bool), (a && true) = a", ["intros", "cases a; rfl"]),
    ("Bool.true_and", "∀ (a : Bool), (true && a) = a", ["intros", "cases a; rfl"]),
    ("Bool.and_false", "∀ (a : Bool), (a && false) = false", ["intros", "cases a; rfl"]),
    ("Bool.false_and", "∀ (a : Bool), (false && a) = false", ["intros", "cases a; rfl"]),
    ("Bool.or_true", "∀ (a : Bool), (a || true) = true", ["intros", "cases a; rfl"]),
    ("Bool.true_or", "∀ (a : Bool), (true || a) = true", ["intros", "cases a; rfl"]),
    ("Bool.or_false", "∀ (a : Bool), (a || false) = a", ["intros", "cases a; rfl"]),
    ("Bool.false_or", "∀ (a : Bool), (false || a) = a", ["intros", "cases a; rfl"]),
    
    # --- Eq ---
    ("Eq.subst", "∀ (α : Type) (p : α → Prop) (a b : α), a = b → p a → p b", ["intros", "subst ‹a = b›", "assumption"]),
    
    # --- List ---
    ("List.append_cons", "∀ (α : Type) (a : α) (as bs : List α), (a :: as) ++ bs = a :: (as ++ bs)", ["intros", "rfl"]),
    ("List.length_nil", "∀ (α : Type), ([] : List α).length = 0", ["intros", "rfl"]),
    ("List.length_cons", "∀ (α : Type) (a : α) (as : List α), (a :: as).length = Nat.succ as.length", ["intros", "rfl"]),
    ("List.reverse_nil", "∀ (α : Type), ([] : List α).reverse = []", ["intros", "rfl"]),
    
    # --- Nat ---
    # Core Nat lemmas
    ("Nat.succ_eq_add_one", "∀ (n : Nat), Nat.succ n = n + 1", ["intros", "rfl"]),
    ("Nat.add_assoc_core", "∀ (n m k : Nat), (n + m) + k = n + (m + k)", ["intros", "induction n", "simp", "simp"]),
    
    # --- Prop ---
    ("or_assoc", "∀ (P Q R : Prop), (P ∨ Q) ∨ R ↔ P ∨ (Q ∨ R)", ["intros", "constructor; intro h; cases h; repeat (cases ‹_ ∨ _›); repeat (first | left | right); assumption"]),
    ("or_left_comm", "∀ (P Q R : Prop), P ∨ (Q ∨ R) ↔ Q ∨ (P ∨ R)", ["intros", "constructor; intro h; repeat (cases h); repeat (first | left | right); assumption"]),
    ("and_left_comm", "∀ (P Q R : Prop), P ∧ (Q ∧ R) ↔ Q ∧ (P ∧ R)", ["intros", "constructor; intro h; repeat (cases h); repeat (constructor); assumption"]),
    ("imp_and", "∀ (P Q R : Prop), (P → Q ∧ R) ↔ (P → Q) ∧ (P → R)", ["intros", "constructor; intros; constructor; intro h; cases ‹P → Q ∧ R›; assumption"]), # fixing later if fails
    ("or_and_left", "∀ (P Q R : Prop), (P ∨ Q) ∧ R ↔ (P ∧ R) ∨ (Q ∧ R)", ["intros", "constructor; intro h; cases h; cases ‹P ∨ Q›; repeat (first | left | right | constructor); assumption"]),
    ("and_or_left", "∀ (P Q R : Prop), P ∧ (Q ∨ R) ↔ (P ∧ Q) ∨ (P ∧ R)", ["intros", "constructor; intro h; cases h; cases ‹Q ∨ R›; repeat (first | left | right | constructor); assumption"]),
    
    # --- Decidable ---
    ("decide_eq_true_eq", "∀ (P : Prop) [Decidable P], decide P = true ↔ P", ["intros", "constructor; intro h; exact of_decide_eq_true h; intro h; exact decide_eq_true h"]),
    ("decide_eq_false_eq", "∀ (P : Prop) [Decidable P], decide P = false ↔ ¬P", ["intros", "constructor; intro h; exact of_decide_eq_false h; intro h; exact decide_eq_false h"]),
]

def setup_project():
    os.makedirs(PROJECT_NAME, exist_ok=True)
    with open(f"{PROJECT_NAME}/lakefile.lean", "w") as f:
        f.write(f"import Lake\nopen Lake DSL\npackage {PROJECT_NAME} {{ }}\nlean_lib Theorems {{ }}")
    with open(f"{PROJECT_NAME}/Theorems.lean", "w") as f:
        f.write("import Lean\n")

def main():
    setup_project()
    server = Server(project_path=PROJECT_NAME)
    results = []
    
    for name, stmt, gold in NEW_THEOREMS:
        print(f"Verifying {name}...")
        try:
            state = server.goal_start(stmt)
            for tac in gold:
                state = server.goal_tactic(state, tac)
            if not state.goals:
                results.append({"name": name, "stmt": stmt, "gold": gold})
                print(f"  OK: {name}")
            else:
                print(f"  FAIL: {name} (goals left)")
        except Exception as e:
            print(f"  ERROR: {name} -> {str(e)}")
            
    server._close()
    with open("new_thms_core_verified.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
