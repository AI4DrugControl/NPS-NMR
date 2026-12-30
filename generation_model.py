import math

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_q = nn.Linear(512, 512)
        self.fc_k = nn.Linear(512, 512)
        self.fc_v = nn.Linear(512, 512)
        self.fc_o = nn.Linear(512, 512)
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(512)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, keys, valid=None):
        def heads(x):
            return x.view(*x.shape[:2], 8, 64).transpose(1, 2)

        query, keys = self.ln1(query), self.ln1(keys)
        q, k, v = heads(self.fc_q(query)), heads(self.fc_k(keys)), heads(self.fc_v(keys))
        scores = q @ k.transpose(-1, -2) / math.sqrt(64)
        if valid is not None:
            scores = scores.masked_fill(~valid[:, None, None, :], -1e9)
        features = self.dropout(scores.softmax(dim=-1)) @ v
        out = features.transpose(1, 2).contiguous().view_as(query)
        return self.ln2(query + self.dropout(self.fc_o(out)))


class InducedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, 32, 512))
        self.mab1 = Attention()
        self.mab2 = Attention()

    def forward(self, x, valid):
        latent = self.mab1(self.I.expand(len(x), -1, -1), x, valid)
        return self.mab2(x, latent)


class Pooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, 4, 512))
        self.mab = Attention()

    def forward(self, x, valid):
        return self.mab(self.S.expand(len(x), -1, -1), x, valid)


class PeakEncoder(nn.Module):
    def __init__(self, proton=False):
        super().__init__()
        self.proton = proton
        projection = nn.Sequential(
            nn.Linear(9 if proton else 2, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
        )
        if proton:
            self.split_embedding = nn.Embedding(22, 128)
            self.continuous_proj = projection
            self.feature_fusion = nn.Sequential(
                nn.Linear(640, 512), nn.ReLU(), nn.LayerNorm(512), nn.Dropout(0.1)
            )
        else:
            self.input_proj = projection
        self.isab_layers = nn.ModuleList(InducedAttention() for _ in range(6))
        self.pma = Pooling()
        self.output_proj = nn.Sequential(
            nn.Linear(512, 512), nn.LayerNorm(512), nn.Dropout(0.1), nn.ReLU(), nn.Linear(512, 512)
        )
        self.pad_token = nn.Parameter(torch.randn(1, 1, 512))

    def forward(self, features, valid):
        if self.proton:
            values = self.continuous_proj(torch.cat((features[..., :2], features[..., 3:]), -1))
            splitting = self.split_embedding(features[..., 2].long())
            x = self.feature_fusion(torch.cat((values, splitting), -1))
            if not valid.all():
                x = torch.where(valid.unsqueeze(-1), x, self.pad_token)
        else:
            x = self.input_proj(features)
        for layer in self.isab_layers:
            x = layer(x, valid)
        pooled = self.pma(x, valid)
        return self.output_proj(x), pooled


class FormulaEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 1024), nn.GELU(), nn.LayerNorm(1024), nn.Linear(1024, 512), nn.LayerNorm(512)
        )

    def forward(self, formula):
        return self.net(formula).unsqueeze(1)


class StructureModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.c_encoder = PeakEncoder()
        self.h_encoder = PeakEncoder(proton=True)
        self.formula_encoder = FormulaEncoder()
        config = T5Config(
            vocab_size=vocab_size,
            decoder_start_token_id=0,
            d_model=512,
            d_kv=64,
            d_ff=2048,
            num_layers=6,
            num_heads=8,
            dropout_rate=0.1,
        )
        self.t5 = T5ForConditionalGeneration(config)
        self.t5.encoder.block.requires_grad_(False)
        self.t5.encoder.final_layer_norm.requires_grad_(False)

    def forward(self, carbon, c_mask, proton, h_mask, formula, labels=None, **options):
        c, c_pool = self.c_encoder(carbon, c_mask)
        h, h_pool = self.h_encoder(proton, h_mask)
        encoded = torch.cat((c, h, c_pool, h_pool, self.formula_encoder(formula)), dim=1)
        global_mask = c_mask.new_ones((len(c), 9))
        valid = torch.cat((c_mask, h_mask, global_mask), dim=1).long()
        inputs = dict(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), attention_mask=valid)
        if labels is not None:
            return self.t5(**inputs, labels=labels).loss
        return self.t5.generate(
            **inputs, max_length=82, top_k=None, pad_token_id=0, bos_token_id=1, eos_token_id=2, **options
        )
