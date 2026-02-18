#!/usr/bin/env python3
"""
Comprehensive LeanDojo diagnosis script.
Tests each component to find the exact failure point.
"""

import os
import sys
import subprocess
from pathlib import Path

print("="*60)
print("LEANDOJO TRACING DIAGNOSIS")
print("="*60)

# Test 1: Environment variables
print("\n[TEST 1] Environment Variables")
print("-" * 40)
github_token = os.environ.get("GITHUB_ACCESS_TOKEN")
if github_token:
    print(f"✅ GITHUB_ACCESS_TOKEN: {github_token[:20]}...")
else:
    print("❌ GITHUB_ACCESS_TOKEN: Not set")

# Test 2: LeanDojo import
print("\n[TEST 2] LeanDojo Import")
print("-" * 40)
try:
    os.environ["GITHUB_ACCESS_TOKEN"] = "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"
    from lean_dojo_v2.lean_dojo import trace
    from lean_dojo_v2.lean_dojo.data_extraction.lean import LeanGitRepo
    print("✅ LeanDojo imports successful")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 3: Cache directory
print("\n[TEST 3] Cache Directory")
print("-" * 40)
cache_dir = Path.home() / ".cache/lean_dojo"
if cache_dir.exists():
    print(f"✅ Cache exists: {cache_dir}")
    cached_repos = list(cache_dir.glob("*mathlib4*"))
    print(f"   Found {len(cached_repos)} Mathlib caches:")
    for repo in cached_repos:
        print(f"   - {repo.name}")
else:
    print(f"❌ Cache not found: {cache_dir}")

# Test 4: Specific cache
print("\n[TEST 4] Specific Mathlib Cache")
print("-" * 40)
mathlib_cache = Path("/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d")
if mathlib_cache.exists():
    print(f"✅ Cache exists: {mathlib_cache}")
    
    # Check lean-toolchain
    toolchain_file = mathlib_cache / "lean-toolchain"
    if toolchain_file.exists():
        with open(toolchain_file) as f:
            toolchain = f.read().strip()
        print(f"   Lean toolchain: {toolchain}")
    
    # Check if .olean files exist
    olean_files = list(mathlib_cache.glob("**/*.olean"))
    print(f"   .olean files: {len(olean_files)}")
    
    # Check if .trace.xml files exist
    trace_files = list(mathlib_cache.glob("**/*.trace.xml"))
    print(f"   .trace.xml files: {len(trace_files)}")
    
else:
    print(f"❌ Cache not found")

# Test 5: Lean version
print("\n[TEST 5] Lean Version Check")
print("-" * 40)
try:
    result = subprocess.run(
        ["lean", "--version"],
        capture_output=True,
        text=True,
        timeout=5
    )
    print(f"✅ System Lean: {result.stdout.strip()}")
except Exception as e:
    print(f"❌ Lean not found: {e}")

try:
    result = subprocess.run(
        ["lake", "env", "lean", "--version"],
        cwd=mathlib_cache,
        capture_output=True,
        text=True,
        timeout=5
    )
    print(f"✅ Mathlib Lean: {result.stdout.strip()}")
except Exception as e:
    print(f"❌ Mathlib Lean failed: {e}")

# Test 6: Try to create repo object
print("\n[TEST 6] LeanGitRepo Creation")
print("-" * 40)
try:
    repo = LeanGitRepo(
        "https://github.com/leanprover-community/mathlib4",
        "9837ca9d65d9de6fad1ef4381750ca688774e608"
    )
    print(f"✅ Repo object created")
    print(f"   URL: {repo.url}")
    print(f"   Commit: {repo.commit}")
except Exception as e:
    print(f"❌ Repo creation failed: {e}")
    import traceback
    traceback.print_exc()

# Test 7: Check .olean compatibility
print("\n[TEST 7] .olean File Compatibility")
print("-" * 40)
sample_olean = mathlib_cache / ".lake/build/lib/Mathlib/Init.olean"
if sample_olean.exists():
    print(f"✅ Sample .olean exists: {sample_olean}")
    
    # Try to read it with Lean
    test_lean = mathlib_cache / "TestImport.lean"
    with open(test_lean, 'w') as f:
        f.write("import Mathlib.Init\n#check Nat\n")
    
    try:
        result = subprocess.run(
            ["lake", "env", "lean", "TestImport.lean"],
            cwd=mathlib_cache,
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            print("✅ .olean files are compatible")
        else:
            print(f"❌ .olean incompatible:")
            print(f"   {result.stderr[:200]}")
    except Exception as e:
        print(f"❌ Test failed: {e}")
    finally:
        if test_lean.exists():
            test_lean.unlink()
else:
    print(f"❌ Sample .olean not found")

# Test 8: Try minimal trace
print("\n[TEST 8] Minimal Trace Attempt")
print("-" * 40)
try:
    print("Attempting to trace repo...")
    print("(This may take a minute...)")
    
    # Try to access the traced repo
    from lean_dojo_v2.lean_dojo.data_extraction.lean import LeanGitRepo
    repo = LeanGitRepo(
        "https://github.com/leanprover-community/mathlib4",
        "9837ca9d65d9de6fad1ef4381750ca688774e608"
    )
    
    # Check if already traced
    print(f"Repo path: {repo.path}")
    print(f"Repo exists: {repo.path.exists()}")
    
    # Try to get dependencies
    print("Checking dependencies...")
    from lean_dojo_v2.lean_dojo.data_extraction.lean import get_dependencies
    deps = get_dependencies(repo)
    print(f"✅ Dependencies loaded: {len(deps)} repos")
    
except Exception as e:
    print(f"❌ Trace failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("DIAGNOSIS COMPLETE")
print("="*60)
