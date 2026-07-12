import torch
import torch.nn as nn
from transformers import BertModel


class Model(nn.Module):

    def __init__(self, config):
        super(Model, self).__init__()
        self.config = config
        self.num_labels = config.num_labels
        self.bert = BertModel(config)
        self.lstm = nn.LSTM(768, 768 // 2, num_layers=1, batch_first=True,
                            bidirectional=True)
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)

        self.max_width = 64
        self.width_embedding = nn.Embedding(self.max_width + 1, 64)

        self.frame_embedding = nn.Embedding(config.num_frames, 128)

        # Inter-argument self-attention: let arguments see each other within a sentence
        self.inter_arg_attn = nn.MultiheadAttention(
            embed_dim=768, num_heads=4, batch_first=True, dropout=classifier_dropout
        )

        # MLP classifier: [h_start; h_end; h_max; h_avg; width_emb; frame_emb; inter_arg_ctx]
        # 768 * 4 + 64 + 128 + 768 = 4032
        feat_dim = 768 * 4 + 64 + 128 + 768
        self.arg_proj = nn.Linear(feat_dim - 768, 768)  # project span features to 768 for MHA
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 768),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(768, config.num_labels)
        )

        # Frame→role mask
        mask = config.frame_role_mask
        self.register_buffer('frame_role_mask', mask)

    def _encode_arg(self, input_ids, attention_mask, device):
        """Encode a single argument's tokenized input with BERT."""
        bert_out = self.bert(input_ids=input_ids.unsqueeze(0), attention_mask=attention_mask.unsqueeze(0),
                             output_hidden_states=True)
        hidden = (bert_out["hidden_states"][-4] + bert_out["hidden_states"][-3] +
                  bert_out["hidden_states"][-2] + bert_out["hidden_states"][-1]) / 4
        return hidden.squeeze(0)  # (L, 768)

    def _build_span_repr(self, hidden_token, arg_start, arg_end, width, frame_label, device):
        """Build enriched span representation for one argument."""
        h_start = hidden_token[arg_start, :]       # (768,)
        h_end = hidden_token[arg_end, :]           # (768,)
        inner = hidden_token[arg_start:arg_end + 1, :]  # (span_len, 768)
        h_max = inner.max(dim=0)[0]                # (768,)
        h_avg = inner.mean(dim=0)                  # (768,)
        w_emb = self.width_embedding(torch.tensor(width, dtype=torch.long, device=device))
        fl_tensor = frame_label if isinstance(frame_label, torch.Tensor) else torch.tensor(frame_label, dtype=torch.long, device=device)
        f_emb = self.frame_embedding(fl_tensor)  # (128,)
        return torch.cat([h_start, h_end, h_max, h_avg, w_emb, f_emb], dim=-1)  # (3264,)

    def forward(self, input_ids_list=None, attention_mask_list=None, target=None, labels=None,
                frame_label=None, device=None, for_test=False):
        all_logits = []
        all_labels = []

        for b in range(len(input_ids_list)):
            sent_inputs = input_ids_list[b]
            sent_masks = attention_mask_list[b]
            sent_targets = target[b]
            n_args = len(sent_inputs)
            fl = frame_label[b]

            # Step 1: BERT-encode each argument
            span_feats = []
            for a in range(n_args):
                input_ids = torch.tensor(sent_inputs[a], dtype=torch.long, device=device)
                attn_mask = torch.tensor(sent_masks[a], dtype=torch.long, device=device)
                hidden = self._encode_arg(input_ids, attn_mask, device)

                s, e = sent_targets[a]
                width = min(e - s, self.max_width)
                feat = self._build_span_repr(hidden, s, e, width, fl, device)
                span_feats.append(feat)

            span_feats_stacked = torch.stack(span_feats, dim=0)  # (n_args, 3264)
            span_feats_stacked = self.dropout(span_feats_stacked)

            # Step 2: Project to attention dim and apply inter-arg self-attention
            arg_repr = self.arg_proj(span_feats_stacked).unsqueeze(0)  # (1, n_args, 768)
            if n_args > 1:
                attn_out, _ = self.inter_arg_attn(arg_repr, arg_repr, arg_repr)
                inter_ctx = attn_out.squeeze(0)  # (n_args, 768)
            else:
                inter_ctx = torch.zeros(n_args, 768, device=device)

            # Step 3: Classify
            combined = torch.cat([span_feats_stacked, inter_ctx], dim=-1)  # (n_args, 4032)
            logits = self.classifier(combined)

            # Frame→Role mask
            role_mask = self.frame_role_mask[fl].unsqueeze(0).expand(n_args, -1)
            logits = torch.where(role_mask, logits, logits - 10.0)

            all_logits.append(logits)
            if not for_test and labels is not None:
                sent_labels = torch.tensor(labels[b], dtype=torch.long, device=device)
                all_labels.append(sent_labels)

        logits_cat = torch.cat(all_logits, dim=0)

        if for_test or labels is None:
            loss = None
        else:
            labels_cat = torch.cat(all_labels, dim=0)
            loss_fc = torch.nn.CrossEntropyLoss()
            loss = loss_fc(logits_cat, labels_cat)

        return {
            "logits": logits_cat,
            "loss": loss
        }
