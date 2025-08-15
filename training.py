import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter, defaultdict
from os import walk
from Transformer import Transformer
import pandas as pd
import re

df_iter = pd.read_csv('data/en-fr.csv', iterator=True, chunksize=10000)
df = next(df_iter)
print(df.head())
print(df.columns)


def normalize(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def clean_df(df):
    df['en'] = df['en'].astype(str).apply(normalize)
    df['fr'] = df['fr'].astype(str).apply(normalize)

    df = df[df['en'].str.split().str.len() <=100]
    df = df[df['fr'].str.split().str.len() <=100]
    return df

PAD, BOS, EOS, UNK = 0, 1, 2, 3

def basic_tok(s):
    return s.split()

def build_vocab(sentences, min_freq=2):
    counter = Counter()
    for s in sentences:
        counter.update(basic_tok(s))
    itos = ['<pad>', '<bos>', '<eos>', '<unk>']
    for w, c in counter.items():
        if c >= min_freq:
            itos.append(w)

    stoi = defaultdict(lambda: UNK, {w: i for i, w in enumerate(itos)})
    return stoi, itos

def encode_src(s, stoi):
    return [stoi[w] for w in basic_tok(s)] + [EOS]
def envode_tgt(s, stoi):
    return [BOS] + [stoi[w] for w in basic_tok(s)] + [EOS]



class TranslationDataset(Dataset):
    def __init__(self, en_sent, fr_sent, en_stoi, fr_stoi):
        self.src = [encode_src(s, en_stoi) for s in en_sent]
        self.tgt = [envode_tgt(s, fr_stoi) for s in fr_sent]

    def __len__(self):
        return len(self.src)
    def __getitem__(self, idx):
        return self.src[idx], self.tgt[idx]

def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_max = max(len(s) for s in src_batch)
    tgt_max = max(len(t) for t in tgt_batch)

    src_tensor = torch.full((len(batch), src_max), PAD, dtype=torch.long)
    tgt_tensor = torch.full((len(batch), tgt_max), PAD, dtype=torch.long)

    for i, s in enumerate(src_batch):
        src_tensor[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    for i, t in enumerate(tgt_batch):
        tgt_tensor[i, :len(t)] = torch.tensor(t, dtype=torch.long)

    tgt_in = tgt_tensor[:, :-1]
    tgt_out = tgt_tensor[:, 1:]
    return src_tensor, tgt_in, tgt_out



