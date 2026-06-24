

# import torch
# import torch.nn as nn
# from torch.nn import functional as F

# torch.manual_seed(1337)

# class Head(nn.Module):
    
#     def __init__(self, head_size, dropout, n_embd, block_size):
#         super().__init__()
#         self.key = nn.Linear(n_embd, head_size, bias=False)
#         self.query = nn.Linear(n_embd, head_size, bias=False)
#         self.value = nn.Linear(n_embd, head_size, bias=False)
#         self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x):
#         B,T,C = x.shape
#         k = self.key(x)
#         q = self.query(x)
#         wei = q @ k.transpose(-2,-1) * C**-0.5
#         wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
#         wei = F.softmax(wei, dim=-1)
#         wei = self.dropout(wei)
#         v = self.value(x)
#         out = wei @ v
#         return out

# class MultiHeadAttention(nn.Module):

#     def __init__(self, num_heads, head_size, dropout, n_embd):
#         super().__init__()
#         self.heads = nn.ModuleList([Head(head_size=head_size, dropout=dropout, n_embd=n_embd) for _ in range(num_heads)])
#         self.projs = nn.Linear(n_embd, n_embd)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x):
#         out = torch.cat([h(x) for h in self.heads], dim=-1)
#         out = self.dropout(self.projs(out))
#         return out
    
# class FeedForward(nn.Module):

#     def __init__(self, n_embd, dropout):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(n_embd, 4*n_embd),
#             nn.ReLU(),
#             nn.Linear(4* n_embd, n_embd),
#             nn.Dropout(dropout)
#         )

#     def forward(self, x):
#         return self.next(x)
    
# class Block(nn.Module):

#     def __init__(self, n_embd, num_head, dropout, block_size):
#         super().__init__()
#         head_size = n_embd // num_head
#         self.sa = MultiHeadAttention(num_head, head_size, n_embd, dropout, n_embd, block_size)
#         self.ffwd = FeedForward(n_embd, dropout=dropout)
#         self.ln1 = nn.LayerNorm(n_embd)
#         self.ln2 = nn.LayerNorm(n_embd)

#     def forward(self, x):
#         x = x + self.sa(self.ln1(x))
#         x = x + self.sa(self.ln2(x))
#         return x
    
# class GPT(nn.Module):

#     def __init__(self,vocab_size, n_embd, block_size, num_head, n_layer, dropout, device):
#         super().__init__()
#         self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
#         self.position_embedding = nn.Embedding(block_size, n_embd)
#         self.blocks = nn.Sequential(*[Block(num_head=num_head, dropout=dropout, n_embd=n_embd, block_size=block_size) for _ in range(n_layer)])
#         self.ln_f = nn.LayerNorm(n_embd)
#         self.lm_head = nn.Linear(n_embd, vocab_size)

#     def forward(self, idx, targets=None):
#         B,T = idx.shape

#         tok_emb = self.token_embedding_table(idx)
#         pos_emb = self.position_embedding(torch.arange(T, device=device))
#         x = tok_emb + pos_emb
#         x = self.blocks(x)
#         x = self.ln_f(x)
#         logits = self.lm_head(x)

#         if targets is None:
#             loss = None
#         else:
#             B,T,C = logits.shape
#             logits = logits.view(B*T,C)
#             targets = targets.view(B*T)
#             loss = F.cross_entropy(logits, targets)

#         return logits, loss
    
#     def generate(self, idx, max_new_tokens):
#         for _ in range(max_new_tokens):
#             idx_cond = idx[:, -block_size:]
#             logits, loss = self(idx_cond)
#             logits = logits[:,-1,:]
#             probs = F.softmax(logits, dim=-1)
#             idx_next = torch.multinomial(probs, num_samples=1)
#             idx = torch.cat((idx, idx_next), dim=1)
#         return idx


import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

class Head(nn.Module):
    def __init__(self, head_size, dropout, n_embd, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, dropout, n_embd, block_size):  
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size=head_size, dropout=dropout, n_embd=n_embd, block_size=block_size) for _ in range(num_heads)])
        self.projs = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.projs(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)  # fix 2

class Block(nn.Module):
    def __init__(self, n_embd, num_head, dropout, block_size):
        super().__init__()
        head_size = n_embd // num_head
        self.sa = MultiHeadAttention(num_heads=num_head, head_size=head_size, dropout=dropout, n_embd=n_embd, block_size=block_size)  # fix 1
        self.ffwd = FeedForward(n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))  # fix 3
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, num_head, n_layer, dropout, device):
        super().__init__()
        self.device = device        
        self.block_size = block_size  
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(num_head=num_head, dropout=dropout, n_embd=n_embd, block_size=block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=self.device)) 
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]  # fix 5
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx