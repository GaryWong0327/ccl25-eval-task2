import torch
import torch.nn as nn
from transformers import BertModel

class Model(nn.Module):

    def __init__(self, config):
        super(Model, self).__init__()
        self.config = config
        self.num_labels = config.num_labels
        self.inner_dim = 64
        self.bert = BertModel(config)
        self.lstm = nn.LSTM(768, 768 // 2, num_layers=1, batch_first=True,
                            bidirectional=True)
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )

        self.dropout = nn.Dropout(classifier_dropout)
        self.dense = nn.Linear(config.hidden_size, config.num_labels * self.inner_dim * 2)

        # T5-style learned relative position bias
        # Covers relative distances from -max_rel_pos to +max_rel_pos
        self.max_rel_pos = 128
        self.rel_pos_bias = nn.Parameter(
            torch.zeros(config.num_labels, 2 * self.max_rel_pos + 1)
        )
        nn.init.normal_(self.rel_pos_bias, std=0.02)

    def forward(self, input_ids=None, attention_mask=None, labels=None, target=None, device=None, for_test=False):

        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

        hidden_token = bert_out.last_hidden_state
        # hidden_token = (bert_out["hidden_states"][-2] + bert_out["hidden_states"][-1]) / 2
        outputs = self.dense(hidden_token)
        # lstm_out, (hidden, _) = self.lstm(hidden_token)
        # outputs = self.dense(lstm_out)
        outputs = torch.split(outputs, self.inner_dim * 2, dim=-1)
        # outputs:(batch_size, seq_len, ent_type_size, inner_dim*2)
        outputs = torch.stack(outputs, dim=-2)
        # qw,kw:(batch_size, seq_len, ent_type_size, inner_dim)
        qw, kw = outputs[..., :self.inner_dim], outputs[..., self.inner_dim:]

        # T5-style relative position bias (replaces RoPE)
        # logits:(batch_size, ent_type_size, seq_len, seq_len)
        logits = torch.einsum('bmhd,bnhd->bhmn', qw, kw)
        logits = logits / self.inner_dim ** 0.5

        seq_len = hidden_token.shape[1]
        positions = torch.arange(seq_len, device=device)
        distances = positions.unsqueeze(1) - positions.unsqueeze(0)
        distances = distances.clamp(-self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        rel_bias = self.rel_pos_bias[:, distances]  # (num_labels, L, L)
        logits = logits + rel_bias.unsqueeze(0)  # (B, num_labels, L, L)

        logits = logits.squeeze(1)

        if for_test:
            loss = None
        else:
            # loss_fct = nn.CrossEntropyLoss()
            # loss = loss_fct(H_logits.view(-1, 2), labels.view(-1))
            loss = self.compute_loss(logits, labels, attention_mask)
        return {
            "logits": logits,
            "loss": loss
        }

    def compute_loss(self, logits, labels, attention_mask):
        H_attention_mask = torch.triu(
            torch.matmul(attention_mask.unsqueeze(2).float(), attention_mask.unsqueeze(1).float()), diagonal=0)
        loss1 = torch.sum(torch.exp(-logits) * H_attention_mask * labels, dim=(1, 2))
        loss2 = torch.sum(torch.exp(logits) * H_attention_mask * (1 - labels), dim=(1, 2))
        loss = torch.sum(torch.log(1 + loss1 + 1e-9) + torch.log(1 + loss2 + 1e-9)) / (H_attention_mask.shape[0])
        return loss
