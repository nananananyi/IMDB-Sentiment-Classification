
from collections import Counter
import torch
from torch.utils.data import TensorDataset

PAD_ID = 0
UNK_ID = 1


def build_vocab(texts, max_vocab=30000, min_freq=2):
    counter = Counter()

    for text in texts:
        counter.update(text.split())

    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}

    for word, count in counter.most_common():
        if count < min_freq or len(vocab) >= max_vocab:
            break

        vocab[word] = len(vocab)

    return vocab


def encode_text(text, vocab, max_len=256):
    tokens = text.split()

    # 过长的评论保留开头和结尾
    if len(tokens) > max_len:
        half = max_len // 2
        tokens = tokens[:half] + tokens[-(max_len-half):]

    ids = [vocab.get(word, UNK_ID) for word in tokens]

    if not ids:
        ids = [UNK_ID]

    length = len(ids)

    # 补齐至统一长度
    ids += [PAD_ID] * (max_len - length)

    return ids, length


def make_dataset(df, vocab, max_len=256):
    sequences = []
    lengths = []

    for text in df["deep_text"].fillna(""):
        ids, length = encode_text(text, vocab, max_len)

        sequences.append(ids)
        lengths.append(length)

    return TensorDataset(
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(
            df["label"].to_numpy(),
            dtype=torch.long
        )
    )
