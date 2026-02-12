import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import time
import numpy as np

# --- CONFIGURATION (CORRUPTION DETECTION) ---
NUM_THEOREMS_TRAIN = 1000   
NUM_THEOREMS_TEST = 100     
CORRUPTIONS_PER_THEOREM = 50 
BATCH_SIZE = 64
EPOCHS = 10
EMBEDDING_DIM = 64
HIDDEN_DIM = 128
LEARNING_RATE = 0.001

VOCAB_TACTICS = {
    "intro", "intros", "exact", "apply", "have", "let", "assumption", "trivial", "exfalso", "contradiction", 
    "simp", "simp_all", "dsimp", "rw", "rewrite", "rfl", "refl", "ring", "ring_nf", "field_simp", "norm_num", "norm_cast",
    "cases", "rcases", "induction", "constructor", "split", "left", "right", "exists", "use", "refine",
    "linarith", "nlinarith", "polyrith", "linear_combination", "gcongr", "positivity", "decide",
    "specialize", "clear", "subst", "rename_i", "repeat", "all_goals", "by", "calc", "calc", "sorry",
    "->", "<-", ":=", 
}

# --- AGGRESSIVE CORRUPTION LOGIC ---
def corrupt_syntax(proof_steps):
    if not proof_steps: return None
    # Flatten steps into a single string of tokens first
    full_text = "\n".join([s['tactic'] for s in proof_steps])
    tokens = full_text.split()
    
    if len(tokens) < 3: return None
    
    op = random.choice(["shuffle_window", "drop_token", "insert_junk", "reverse_window"])
    
    try:
        if op == "shuffle_window":
            # Shuffle a small window of 3-5 tokens (breaks grammar)
            idx = random.randint(0, len(tokens)-4)
            window = tokens[idx:idx+4]
            random.shuffle(window)
            tokens[idx:idx+4] = window
            
        elif op == "drop_token":
            # Drop a random important token
            idx = random.randint(0, len(tokens)-1)
            tokens.pop(idx)
            
        elif op == "insert_junk":
            # Insert a random vocab word in a weird place
            idx = random.randint(0, len(tokens))
            tokens.insert(idx, random.choice(list(VOCAB_TACTICS)))
            
        elif op == "reverse_window":
            # Reverse 3 tokens (e.g., "simp [a]" -> "[a] simp")
            idx = random.randint(0, len(tokens)-3)
            window = tokens[idx:idx+3]
            tokens[idx:idx+3] = window[::-1]
            
        return " ".join(tokens)
    except: return None
    return None

def process_theorems(theorems):
    samples = []
    for thm in theorems:
        original_steps = [s['tactic'] for s in thm['proof_steps']]
        original_proof = "\n".join(original_steps)
        
        # 1 Valid Copy
        samples.append({"proof": original_proof, "label": 1})
            
        generated = set()
        attempts = 0
        while len(generated) < CORRUPTIONS_PER_THEOREM and attempts < CORRUPTIONS_PER_THEOREM*5:
            attempts += 1
            corr = corrupt_syntax(thm['proof_steps'])
            if corr and corr != original_proof and corr not in generated:
                generated.add(corr)
                samples.append({"proof": corr, "label": 0})
    return samples

class Tokenizer:
    def __init__(self):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1, "<ID>": 2}
        for t in VOCAB_TACTICS:
            if t not in self.token2idx: self.token2idx[t] = len(self.token2idx)
                
    def tokenize(self, text):
        return [t for t in text.replace(';', ' ').replace('[',' ').replace(']',' ').replace(',', ' ').split() if t.strip()]

    def encode(self, text):
        raw_tokens = self.tokenize(text)
        encoded = []
        for t in raw_tokens:
            if t in self.token2idx: encoded.append(self.token2idx[t])
            else: encoded.append(2) 
        return encoded

class ProofLSTM(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return self.fc(h[-1])

def run_experiment_corruption():
    print("Reading JSON...")
    try:
        with open("mathlib_massive_all.json", "r", encoding='utf-8') as f:
            all_thms = json.load(f)
    except: return

    random.seed(42)
    random.shuffle(all_thms)
    
    train_thms = all_thms[:NUM_THEOREMS_TRAIN]
    test_thms = all_thms[NUM_THEOREMS_TRAIN : NUM_THEOREMS_TRAIN + NUM_THEOREMS_TEST]
    
    print(f"Generating Synthetic Corruptions...")
    train_data = process_theorems(train_thms)
    test_data = process_theorems(test_thms)
    print(f"Train Samples: {len(train_data)} | Test Samples: {len(test_data)}")
    
    tok = Tokenizer()
    print(f"Vocab: {len(tok.token2idx)}")
    
    def get_batches(data, batch_size, shuffle=True):
        if shuffle: random.shuffle(data)
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            seqs = [torch.tensor(tok.encode(d["proof"]), dtype=torch.long) for d in batch]
            seqs = [s if len(s)>0 else torch.tensor([0], dtype=torch.long) for s in seqs]
            padded = pad_sequence(seqs, batch_first=True, padding_value=0)
            labels = torch.tensor([d["label"] for d in batch], dtype=torch.float32)
            yield padded, labels
            
    model = ProofLSTM(len(tok.token2idx), EMBEDDING_DIM, HIDDEN_DIM)
    opt = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 50:1 imbalance -> weight 20.0 to balance
    pos_weight = torch.tensor([25.0]) 
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    print("Training SYNTAX DETECTOR...")
    for epoch in range(EPOCHS):
        total_loss = 0
        steps = 0
        model.train()
        for X, y in get_batches(train_data, BATCH_SIZE):
            opt.zero_grad()
            out = model(X).squeeze()
            if out.shape != y.shape: out = out.view_as(y)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1
        print(f"Epoch {epoch+1}: Loss {total_loss/steps:.4f}")
        
    print("\nEvaluation on UNSEEN Theorems:")
    model.eval()
    preds, truths = [], []
    sigmoid = nn.Sigmoid()
    
    with torch.no_grad():
        for X, y in get_batches(test_data, BATCH_SIZE, shuffle=False):
            out = sigmoid(model(X).squeeze())
            if out.shape != y.shape: out = out.view_as(y)
            p = (out > 0.5).float().numpy()
            preds.extend(p)
            truths.extend(y.numpy())
            
    print("\nConfusion Matrix:")
    print(confusion_matrix(truths, preds))
    print("\nClassification Report:")
    print(classification_report(truths, preds, target_names=["Invalid", "Valid"]))

if __name__ == "__main__":
    run_experiment_corruption()
