
import torch
from model import GPT

batch_size = 8
block_size = 16
STEPS = 5000
eval_interval = 100
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 64
num_head = 4
n_layer = 4
dropout = 0.2

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

data = torch.tensor(encode(text))

model = GPT(vocab_size, n_embd, block_size, num_head, n_layer, dropout, device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

for step in range(STEPS):

    if step % eval_interval == 0 or iter == STEPS-1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch(data)
    logits, loss = model(xb,yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.save({
    "model_state" : model.state_dict(),
    "vocab_size" : vocab_size,
    "stoi" : stoi,
    "itos" : itos,
    "config" : {
        "block_size" : block_size,
        "n_embd" : n_embd,
        "num_head" : num_head,
        "n_layer" : n_layer,
        "dropout": dropout,
        "device":device,
    }
}, "shakespeare_model.pt")

print("Saved....")