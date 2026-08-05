import json, random
from train_kfold import load_kfold_data, generate_contrastive_dataset, build_vocab

train_valid_samples = load_kfold_data()
if len(train_valid_samples) > 2000:
    random.seed(101)
    train_valid_samples = random.sample(train_valid_samples, 2000)

full_dataset = generate_contrastive_dataset(train_valid_samples)
vocab = build_vocab(full_dataset)

with open('lightweight_vocab.json', 'w') as f:
    json.dump(vocab, f)
print("Saved lightweight_vocab.json!", len(vocab))
