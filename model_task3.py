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

        # Span width embedding: embed the length of the argument span
        self.max_width = 64
        self.width_embedding = nn.Embedding(self.max_width + 1, 64)

        # Frame type embedding: embed the frame identity
        self.frame_embedding = nn.Embedding(config.num_frames, 128)

        # MLP classifier: [h_start; h_end; h_max; h_avg; width_emb; frame_emb]
        # 768 * 4 + 64 + 128 = 3264
        feat_dim = 768 * 4 + 64 + 128
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 768),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(768, config.num_labels)
        )

    def forward(self, input_ids=None, attention_mask=None, target=None, labels=None, frame_label=None, device=None, for_test=False):

        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        # hidden_token = bert_out.last_hidden_state
        hidden_token = (bert_out["hidden_states"][-4] + bert_out["hidden_states"][-3] + bert_out["hidden_states"][-2] + bert_out["hidden_states"][-1]) / 4
        # lstm_out, (hidden, _) = self.lstm(hidden_token)
        # hidden_token = lstm_out

        # Build enriched span representation for each sample in batch
        batch_size = hidden_token.shape[0]
        span_features = []
        for i in range(batch_size):
            s, e = target[i]  # argument span start, end (label_idx)

            # Boundary tokens
            h_start = hidden_token[i, s, :]         # (768,)
            h_end = hidden_token[i, e, :]           # (768,)

            # Internal token pooling
            inner = hidden_token[i, s:e + 1, :]     # (span_len, 768)
            h_max = inner.max(dim=0)[0]             # (768,)
            h_avg = inner.mean(dim=0)               # (768,)

            # Span width embedding
            width = min(e - s, self.max_width)
            w_emb = self.width_embedding(torch.tensor(width, dtype=torch.long, device=device))

            # Frame type embedding
            f_emb = self.frame_embedding(frame_label[i])  # (128,)

            feat = torch.cat([h_start, h_end, h_max, h_avg, w_emb, f_emb], dim=-1)  # (3264,)
            span_features.append(feat)

        span_features = torch.stack(span_features, dim=0)  # (B, 3264)
        span_features = self.dropout(span_features)
        logits = self.classifier(span_features)  # (B, num_labels)

        if for_test:
            loss = None
        else:
            loss_fc = torch.nn.CrossEntropyLoss()
            loss = loss_fc(logits, labels)
        return {
            "logits": logits,
            "loss": loss
        }
