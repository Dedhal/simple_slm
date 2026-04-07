import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers, decoders
import math
import os
import re

VOCAB_SIZE     = 8000
EMBED_DIM      = 128
NUM_HEADS      = 2
FF_DIM         = 256
NUM_LAYERS     = 2
SEQ_LEN        = 128
BATCH_SIZE     = 32
EPOCHS         = 3
LR             = 3e-4
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
TOKENIZER_PATH = "tokenizer.json"

def clean_text(text: str) -> str:
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'={2,}.*?={2,}', '', text)
    text = re.sub(
        r'[^a-zA-Z0-9àâäéèêëîïôùûüçæœÀÂÄÉÈÊËÎÏÔÙÛÜÇÆŒ\s\'\-.,!?;:()]',
        ' ', text
    )
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def train_tokenizer(texts, vocab_size=VOCAB_SIZE):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFD(),
        normalizers.Lowercase(),
        normalizers.NFC(),
    ])

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(),
        pre_tokenizers.Punctuation(),
    ])

    tokenizer.decoder = decoders.BPEDecoder(suffix="</w>")

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
        end_of_word_suffix="</w>",
    )

    clean_texts = [clean_text(t) for t in texts]
    tokenizer.train_from_iterator(clean_texts, trainer=trainer)
    tokenizer.save(TOKENIZER_PATH)
    return tokenizer

def load_tokenizer():
    return Tokenizer.from_file(TOKENIZER_PATH)

class WikiDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_len=SEQ_LEN):
        self.seq_len   = seq_len
        self.tokenizer = tokenizer
        self.tokens    = []

        for text in texts:
            ids = tokenizer.encode(text).ids
            self.tokens.extend(ids)

        total = (len(self.tokens) // (seq_len + 1)) * (seq_len + 1)
        self.tokens = self.tokens[:total]

    def __len__(self):
        return len(self.tokens) // (self.seq_len + 1)

    def __getitem__(self, idx):
        start = idx * (self.seq_len + 1)
        chunk = torch.tensor(self.tokens[start : start + self.seq_len + 1], dtype=torch.long)
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

# ─── Modèle ─────────────────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.qkv_proj  = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj  = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scale  = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out  = torch.matmul(attn, v)
        out  = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn  = MultiHeadAttention(embed_dim, num_heads)
        self.ff    = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x

class SimpleSLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_layers, seq_len):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb   = nn.Embedding(seq_len, embed_dim)
        self.blocks    = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        self.norm    = nn.LayerNorm(embed_dim)
        self.head    = nn.Linear(embed_dim, vocab_size, bias=False)
        self.seq_len = seq_len

    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)

        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)

        emb = self.token_emb(x) + self.pos_emb(positions)
        for block in self.blocks:
            emb = block(emb, mask)

        emb    = self.norm(emb)
        logits = self.head(emb)
        return logits

    @torch.no_grad()
    def generate(self, tokenizer, prompt, max_new_tokens=100, temperature=1.0):
        self.eval()
        ids = tokenizer.encode(prompt).ids
        x   = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

        for _ in range(max_new_tokens):
            x_cond  = x[:, -self.seq_len:]
            logits  = self(x_cond)
            logits  = logits[:, -1, :] / temperature
            probs   = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x       = torch.cat([x, next_id], dim=1)

        generated_ids = x[0].tolist()
        return tokenizer.decode(generated_ids)

def train():
    print("Chargement du dataset Wikipedia FR...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train")

    texts = [row["text"] for row in ds.select(range(50_000))]

    if os.path.exists(TOKENIZER_PATH):
        print("Tokenizer existant chargé.")
        tokenizer = load_tokenizer()
    else:
        print("Entraînement du tokenizer...")
        tokenizer = train_tokenizer(texts)
        print("Tokenizer entraîné.")

    print("Construction du dataset...")
    dataset    = WikiDataset(texts, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = SimpleSLM(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        num_layers=NUM_LAYERS,
        seq_len=SEQ_LEN,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=1)

    print(f"Entraînement sur {DEVICE}  —  {sum(p.numel() for p in model.parameters()):,} paramètres")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(DEVICE), y.to(DEVICE)

            logits = model(x)
            loss   = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if step % 200 == 0:
                print(f"  Epoch {epoch+1} | Step {step:5d} | Loss {loss.item():.4f}")

        avg = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} terminée — Loss moyenne : {avg:.4f}")

        torch.save(model.state_dict(), f"slm_epoch{epoch+1}.pt")

    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = train()

    print("\nGénération d'un texte :")
    result = model.generate(tokenizer, prompt="La France est", max_new_tokens=80)
    print(result)