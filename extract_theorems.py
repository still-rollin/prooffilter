import json

# Extracted from generate_data.py (Group A-G)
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
    {"name": "Bool.true_and", "stmt": "∀ (a : Bool), (true && a) = a", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.or_true", "stmt": "∀ (a : Bool), (a || true) = true", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.true_or", "stmt": "∀ (a : Bool), (true || a) = true", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.or_false", "stmt": "∀ (a : Bool), (a || false) = a", "gold": ["intros", "cases a; rfl"]},
    {"name": "Bool.false_or", "stmt": "∀ (a : Bool), (false || a) = a", "gold": ["intros", "cases a; rfl"]},
]

with open("current_theorems.json", "w") as f:
    json.dump(THEOREMS, f, indent=2)
