import torch
import torch.nn as nn

from model import Feedforward, LayerNorm


class MultiheadAttention(nn.Module):
    """Full causal self-attention baseline, matching the GPT notebook style."""
    def __init__(self, cfg):
        super().__init__()
        assert cfg["emb_dim"] % cfg["n_heads"] == 0

        self.d_out = cfg["emb_dim"]
        self.num_heads = cfg["n_heads"]
        self.head_dim = self.d_out // self.num_heads
        self.w_query = nn.Linear(cfg["emb_dim"], self.d_out, bias=cfg["qkv_bias"])
        self.w_key = nn.Linear(cfg["emb_dim"], self.d_out, bias=cfg["qkv_bias"])
        self.w_value = nn.Linear(cfg["emb_dim"], self.d_out, bias=cfg["qkv_bias"])
        self.out_proj = nn.Linear(self.d_out, self.d_out)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.register_buffer(
            "mask", torch.tril(torch.ones(cfg["context_length"], cfg["context_length"]))
        )

    def forward(self, x):
        batch_size, num_tokens, d_in = x.shape
        keys = self.w_key(x)
        values = self.w_value(x)
        queries = self.w_query(x)

        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attention_scores = queries @ keys.transpose(2, 3)
        mask = self.mask.bool()[:num_tokens, :num_tokens]
        attention_scores = attention_scores.masked_fill(mask == 0, float("-inf"))
        attention_weights = torch.softmax(attention_scores / keys.shape[-1] ** 0.5, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context_vector = (attention_weights @ values).transpose(1, 2).contiguous()
        context_vector = context_vector.view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context_vector)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiheadAttention(cfg)
        self.ff = Feedforward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = self.dropout(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.position_embedding = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.Lnorm = LayerNorm(cfg["emb_dim"])
        self.output_layer = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, input_index):
        batch_size, num_tokens = input_index.shape
        tok_emb = self.token_embedding(input_index)
        pos_emb = self.position_embedding(torch.arange(num_tokens, device=input_index.device))
        x = self.dropout(tok_emb + pos_emb)
        x = self.transformer_blocks(x)
        x = self.Lnorm(x)
        return self.output_layer(x)
