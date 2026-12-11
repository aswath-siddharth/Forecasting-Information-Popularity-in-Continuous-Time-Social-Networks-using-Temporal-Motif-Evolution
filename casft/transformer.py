"""Temporal Transformer Encoder matching UM-Data-Intelligence-Lab/CasFT."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention."""

    def __init__(self, temperature: float, attn_dropout: float = 0.2) -> None:
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        if mask is not None:
            attn = attn.masked_fill(mask, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module."""

    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int, dropout: float = 0.1, normalize_before: bool = False) -> None:
        super().__init__()
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        nn.init.xavier_uniform_(self.w_qs.weight)
        nn.init.xavier_uniform_(self.w_ks.weight)
        nn.init.xavier_uniform_(self.w_vs.weight)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5, attn_dropout=dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k).transpose(1, 2)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k).transpose(1, 2)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)

        output, attn = self.attention(q, k, v, mask=mask)
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output = output + residual

        if not self.normalize_before:
            output = self.layer_norm(output)
        return output, attn


class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward network."""

    def __init__(self, d_in: int, d_hid: int, dropout: float = 0.1, normalize_before: bool = False) -> None:
        super().__init__()
        self.normalize_before = normalize_before
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)
        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual
        if not self.normalize_before:
            x = self.layer_norm(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int, dropout: float = 0.1, normalize_before: bool = False) -> None:
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout, normalize_before=normalize_before)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout, normalize_before=normalize_before)

    def forward(self, enc_input, non_pad_mask=None, slf_attn_mask=None):
        enc_output, enc_slf_attn = self.slf_attn(enc_input, enc_input, enc_input, mask=slf_attn_mask)
        enc_output = enc_output * non_pad_mask
        enc_output = self.pos_ffn(enc_output)
        enc_output = enc_output * non_pad_mask
        return enc_output, enc_slf_attn


def get_attn_key_pad_mask(seq_k, seq_q):
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(0)
    return padding_mask.unsqueeze(1).expand(-1, len_q, -1)


def get_subsequent_mask(seq):
    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(torch.ones((len_s, len_s), device=seq.device, dtype=torch.bool), diagonal=1)
    return subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)


class CasFTEncoder(nn.Module):
    """Split local/global temporal-spatial self-attention encoder from CasFT."""

    def __init__(
        self,
        d_model: int = 80,
        d_inner: int = 64,
        n_layers: int = 1,
        n_head: int = 2,
        d_k: int = 32,
        d_v: int = 32,
        dropout: float = 0.1,
        t_scale: float = 1.0,
        global_attention: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.t_scale = t_scale
        self.global_attention = global_attention
        pos = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / (d_model // 2)) for i in range(d_model // 2)],
            dtype=torch.float32,
        )
        self.register_buffer("position_vec", pos)

        self.layer_stack1 = nn.ModuleList([
            EncoderLayer(d_model // 2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)
        ])
        self.layer_stack2 = nn.ModuleList([
            EncoderLayer(d_model // 2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)
        ])

    def temporal_enc(self, time, non_pad_mask):
        result = time.unsqueeze(-1) / self.position_vec * self.t_scale
        result = result.clone()
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, enc_output, event_time, non_pad_mask):
        if self.global_attention:
            slf_attn_mask = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
        else:
            slf_attn_mask_subseq = get_subsequent_mask(non_pad_mask)
            slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
            slf_attn_mask = slf_attn_mask_keypad | slf_attn_mask_subseq

        non_pad_mask_3d = non_pad_mask.unsqueeze(-1).float()
        tem_enc = self.temporal_enc(event_time, non_pad_mask_3d)

        enc_output1 = enc_output[:, :, : self.d_model // 2] + tem_enc
        enc_output2 = enc_output[:, :, self.d_model // 2 :]

        for enc_layer in self.layer_stack1:
            enc_output1, _ = enc_layer(enc_output1, non_pad_mask=non_pad_mask_3d, slf_attn_mask=slf_attn_mask)

        for enc_layer in self.layer_stack2:
            enc_output2, _ = enc_layer(enc_output2, non_pad_mask=non_pad_mask_3d, slf_attn_mask=slf_attn_mask)

        return torch.cat([enc_output1, enc_output2], dim=-1)
