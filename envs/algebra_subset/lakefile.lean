import Lake
open Lake DSL

package algebra_subset where
  -- Use same Lean version as Mathlib cache
  -- leanOptions := #[⟨`pp.unicode.fun, true⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "9837ca9d65d9de6fad1ef4381750ca688774e608"

@[default_target]
lean_lib AlgebraSubset where
  -- This will import only the Algebra modules we care about
