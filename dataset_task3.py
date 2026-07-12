import torch
import codecs
import json
from transformers import BertTokenizer


class Dataset(torch.utils.data.Dataset):

    def __init__(self, json_file, label_file, tokenizer, for_test=False):
        aeda_chars = [".", ";", "?", ":", "!", ",", "，", "。"]
        self.for_test = for_test
        self.tokenizer = tokenizer
        with codecs.open(json_file, 'r', encoding='utf8') as f:
            self.all_data = json.load(f)
        with codecs.open(label_file, 'r', encoding='utf8') as f:
            self.ori_labels = json.load(f)
        self.idx2label = []
        for line in self.ori_labels:
            for fes in line["fes"]:
                if fes["fe_name"] not in self.idx2label:
                    self.idx2label.append(fes["fe_name"])
        self.label2idx = {}
        for i in range(len(self.idx2label)):
            self.label2idx[self.idx2label[i]] = i
        self.num_labels = len(self.idx2label)

        # Build frame→idx mapping
        self.frame2idx = {}
        for i, line in enumerate(self.ori_labels):
            self.frame2idx[line["frame_name"]] = i
        self.num_frames = len(self.frame2idx)

        # Build frame→role mask
        self.frame_role_mask = torch.zeros(self.num_frames, self.num_labels, dtype=torch.bool)
        for f_idx, line in enumerate(self.ori_labels):
            for fes in line["fes"]:
                r_idx = self.label2idx[fes["fe_name"]]
                self.frame_role_mask[f_idx, r_idx] = True

        # Build per-argument data
        self.data = []
        for line in self.all_data:
            text = line["text"]
            target = [line["target"][-1]["start"] + 1, line["target"][-1]["end"] + 1]
            cfn_spans = line["cfn_spans"]
            frame_name = line["frame"]
            frame_label = self.frame2idx[frame_name]
            for spans in cfn_spans:
                if spans["end"] + 1 < target[0]:
                    label_idx = [spans["start"] + 1, spans["end"] + 1]
                elif spans["start"] + 1 > target[1]:
                    label_idx = [spans["start"] + 3, spans["end"] + 3]
                fe_text = text[spans["start"]: spans["end"] + 1]
                self.data.append({
                    'text': text,
                    "label_class": self.label2idx[spans["fe_name"]],
                    "label_idx": label_idx,
                    "sentence_id": line["sentence_id"],
                    "target": target,
                    "fe_text": fe_text,
                    "frame_label": frame_label
                })

        # Group argument indices by sentence_id for inter-argument attention
        self.sent_arg_groups = {}
        for idx, item in enumerate(self.data):
            sid = item["sentence_id"]
            if sid not in self.sent_arg_groups:
                self.sent_arg_groups[sid] = []
            self.sent_arg_groups[sid].append(idx)
        self.sentence_ids = list(self.sent_arg_groups.keys())

    def __len__(self):
        return len(self.sentence_ids)

    def __getitem__(self, item):
        sid = self.sentence_ids[item]
        arg_indices = self.sent_arg_groups[sid]

        input_ids_list = []
        attention_mask_list = []
        label_idx_list = []
        label_list = []
        frame_label = None

        for idx in arg_indices:
            d1 = self.data[idx]
            data = self.tokenizer.encode_plus(list(d1['text']))
            input_ids = data.data['input_ids']
            attention_mask = data.data['attention_mask']
            target = list(d1["target"])
            label_idx = d1["label_idx"]

            # trigger markers
            input_ids = input_ids[0: target[0]] + [1] + input_ids[target[0]: target[1] + 1] + [2] + input_ids[target[1] + 1:]
            attention_mask = attention_mask + [1, 1]

            # argument markers [unused3]/[unused4]
            unused3_id = self.tokenizer.convert_tokens_to_ids('[unused3]')
            unused4_id = self.tokenizer.convert_tokens_to_ids('[unused4]')
            input_ids = input_ids[:label_idx[1] + 1] + [unused4_id] + input_ids[label_idx[1] + 1:]
            attention_mask = attention_mask[:label_idx[1] + 1] + [1] + attention_mask[label_idx[1] + 1:]
            input_ids = input_ids[:label_idx[0]] + [unused3_id] + input_ids[label_idx[0]:]
            attention_mask = attention_mask[:label_idx[0]] + [1] + attention_mask[label_idx[0]:]

            # adjust trigger if argument is before it
            if label_idx[1] < target[0]:
                target = [target[0] + 2, target[1] + 2]

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            label_idx_list.append(label_idx)
            label_list.append(d1["label_class"])
            frame_label = d1["frame_label"]  # same for all args in sentence

        return input_ids_list, attention_mask_list, label_idx_list, label_list, sid, frame_label


if __name__ == '__main__':
    tokenizer = BertTokenizer(
        vocab_file='./chinese_bert_wwm_ext/vocab.txt',
        do_lower_case=True)
    dataset = Dataset("./dataset/cfn-train.json",
                      "./dataset/frame_info.json",
                      tokenizer=tokenizer)

    dataset[0]
