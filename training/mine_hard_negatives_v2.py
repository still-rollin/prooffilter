"""Mine length-matched hard-negative triplets from APRIL (LME + TME).

Fixes a bug in the original miner (mine_hard_negatives.py): it paired
line_at_error (a single wrong line) against correct_proof.split('by')[-1]
(everything after the LAST 'by' in the whole file) as the "positive" --
producing a systematic length/structure confound (positives averaged 121
chars and were 64% multi-line; negatives averaged 55 chars and were 0%
multi-line). Fine-tuning on that data could only ever teach the scorer
"multi-line = correct", not the intended "this specific tactic is correct".

This version line-diffs incorrect_proof against correct_proof (both are
the same file with one tactic mutated) to extract the minimal replacement
line -- a true single-line-for-single-line pair, matched in scope to
line_at_error the way the paper's methodology section describes.

Usage:  PYTORCH_ENABLE_MPS_FALLBACK=1 python -m training.mine_hard_negatives_v2
Writes: datasets/april/hard_negatives_april_v2.json
"""
import difflib
import json
import torch
from tqdm import tqdm

from prooffilter.lightweight_dual_encoder import LightweightFilterTransformer, DataEncoder

MODEL_V5 = "models/massive_neural_filter.pth"
VOCAB_FILE = "models/universal_vocab.json"
SOURCES = [("datasets/april/lme_train.jsonl", 8000), ("datasets/april/tme_train.jsonl", 8000)]
OUTPUT_FILE = "datasets/april/hard_negatives_april_v2.json"
THRESHOLD = 0.4  # keep the "hard" filter: only pairs V5 already scores confidently wrong on

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def matched_correct_line(entry):
    """Line-diff incorrect vs correct proof; return the correct-side replacement
    for the exact diff block whose incorrect side is line_at_error."""
    wrong = entry.get("line_at_error", "").strip()
    if not wrong:
        return None
    ip = entry["incorrect_proof"].split("\n")
    cp = entry["correct_proof"].split("\n")
    sm = difflib.SequenceMatcher(None, ip, cp)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        incorrect_chunk = "\n".join(ip[i1:i2]).strip()
        if incorrect_chunk == wrong or wrong in incorrect_chunk:
            correct_chunk = "\n".join(cp[j1:j2]).strip()
            return correct_chunk if correct_chunk else None
    return None


def mine():
    with open(VOCAB_FILE) as f:
        vocab = json.load(f)
    encoder = DataEncoder(vocab)
    model = LightweightFilterTransformer(len(vocab)).to(device)
    model.load_state_dict(torch.load(MODEL_V5, map_location=device, weights_only=True))
    model.eval()

    hard_pairs = []
    skipped_no_match = 0
    for path, limit in SOURCES:
        with open(path) as f:
            lines = f.readlines()[:limit]
        for line in tqdm(lines, desc=path):
            entry = json.loads(line)
            wrong = entry.get("line_at_error", "").strip()
            context = entry.get("state_at_error") or entry.get("state_before", "")
            if not wrong or not context:
                continue
            correct = matched_correct_line(entry)
            if correct is None or correct == wrong:
                skipped_no_match += 1
                continue

            ids, seg = encoder.encode(context, wrong)
            with torch.no_grad():
                score = torch.sigmoid(model(ids.to(device), seg.to(device))).item()

            if score > THRESHOLD:
                hard_pairs.append({
                    "context": context,
                    "positive": correct,
                    "negative": wrong,
                    "v5_score": score,
                    "source": entry.get("error_type", "lme"),
                })

    with open(OUTPUT_FILE, "w") as f:
        json.dump(hard_pairs, f, indent=2)
    print(f"Mined {len(hard_pairs)} length-matched hard pairs into {OUTPUT_FILE} "
          f"({skipped_no_match} skipped: no clean diff match)")


if __name__ == "__main__":
    mine()
