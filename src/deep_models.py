
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):

    def __init__(self, vocab_size, embed_dim=100,
                 channels=100, dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )

        self.kernel_sizes = [3, 4, 5]

        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, k)
            for k in self.kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            channels * len(self.kernel_sizes), 2
        )

    def forward(self, x, lengths):

        # [B, L] -> [B, L, E] -> [B, E, L]
        x = self.embedding(x).transpose(1, 2)

        features = []

        for conv, k in zip(self.convs, self.kernel_sizes):
            h = F.relu(conv(x))

            # 屏蔽主要由填充位置产生的特征
            valid = (lengths.to(h.device) - k + 1).clamp(min=1)

            positions = torch.arange(
                h.size(2), device=h.device
            )

            mask = positions[None, :] < valid[:, None]

            h = h.masked_fill(
                ~mask[:, None, :],
                torch.finfo(h.dtype).min
            )

            features.append(h.max(dim=2).values)

        h = torch.cat(features, dim=1)

        return self.fc(self.dropout(h))


class BiGRU(nn.Module):

    def __init__(self, vocab_size, embed_dim=100,
                 hidden_size=64, dropout=0.3):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size * 2, 2)

    def forward(self, x, lengths):

        x = self.embedding(x)

        # 避免 GRU 处理无意义的补齐位置
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.gru(packed)

        # 拼接正向与反向的最终隐藏状态
        h = torch.cat(
            [hidden[-2], hidden[-1]],
            dim=1
        )

        return self.fc(self.dropout(h))


def build_model(name, vocab_size):

    if name == "TextCNN":
        return TextCNN(vocab_size)

    if name == "BiGRU":
        return BiGRU(vocab_size)

    raise ValueError(f"未知模型：{name}")
