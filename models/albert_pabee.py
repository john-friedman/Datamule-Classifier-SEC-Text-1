"""Full-precision ALBERT PABEE with per-window multilabel early exits."""
import math
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AlbertModel


class AlbertPabeeForSequenceClassification(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.num_hidden_groups != 1 or config.inner_group_num != 1:
            raise ValueError('This checkpoint requires one shared ALBERT layer')
        self.config = config
        self.albert = AlbertModel(config)
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, config.num_labels)
            for _ in range(config.num_hidden_layers)])

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                patience=None, cutoff=.5):
        patience = getattr(self.config, 'pabee_patience', 4) if patience is None else patience
        if patience < 0 or not 0 < cutoff < 1:
            raise ValueError('patience must be nonnegative and cutoff between zero and one')
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if attention_mask is None:
            attention_mask = input_ids != self.config.pad_token_id
        hidden = self.albert.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        hidden = self.albert.encoder.embedding_hidden_mapping_in(hidden)
        mask = attention_mask[:, None, None, :].bool()
        layer = self.albert.encoder.albert_layer_groups[0].albert_layers[0]
        attention = layer.attention
        qkv_weight = torch.cat([getattr(attention, name).weight for name in ['query', 'key', 'value']])
        qkv_bias = torch.cat([getattr(attention, name).bias for name in ['query', 'key', 'value']])
        active = torch.arange(len(input_ids), device=input_ids.device)
        stable = torch.zeros(len(input_ids), device=input_ids.device, dtype=torch.int32)
        selected = torch.empty((len(input_ids), self.config.num_labels), device=input_ids.device, dtype=torch.float32)
        exits = torch.empty(len(input_ids), device=input_ids.device, dtype=torch.int32)
        previous = None
        boundary = math.log(cutoff/(1-cutoff))
        heads = self.config.num_attention_heads
        width = self.config.hidden_size
        head_width = width//heads
        for depth in range(self.config.num_hidden_layers):
            batch, seq, _ = hidden.shape
            q, k, v = F.linear(hidden, qkv_weight, qkv_bias).view(batch, seq, 3, heads, head_width).unbind(2)
            value = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), attn_mask=mask)
            value = value.transpose(1,2).reshape(batch, seq, width)
            hidden = attention.LayerNorm(hidden+attention.dense(value))
            value = F.gelu(layer.ffn(hidden), approximate='tanh')
            hidden = layer.full_layer_layer_norm(hidden+layer.ffn_output(value))
            if patience == 0 and depth < self.config.num_hidden_layers-1:
                continue
            logits = self.classifiers[depth](self.albert.pooler(hidden[:,0]).tanh()).float()
            if depth == self.config.num_hidden_layers-1:
                selected.index_copy_(0, active, logits)
                exits.index_fill_(0, active, depth+1)
                break
            predictions = logits >= boundary
            if previous is not None:
                stable = torch.where((predictions == previous).all(1), stable+1, 0)
            if depth < patience:
                previous = predictions
                continue
            done = torch.nonzero(stable >= patience, as_tuple=False).flatten()
            if not len(done):
                previous = predictions
                continue
            selected.index_copy_(0, active.index_select(0, done), logits.index_select(0, done))
            exits.index_fill_(0, active.index_select(0, done), depth+1)
            keep = torch.nonzero(stable < patience, as_tuple=False).flatten()
            if not len(keep):
                break
            hidden = hidden.index_select(0, keep)
            mask = mask.index_select(0, keep)
            active = active.index_select(0, keep)
            stable = stable.index_select(0, keep)
            previous = predictions.index_select(0, keep)
        return SimpleNamespace(logits=selected, exit_layers=exits)
