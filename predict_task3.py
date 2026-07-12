#!/usr/bin/python3

import torch
import codecs
import json
from functools import partial
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertConfig, BertTokenizer, BertForTokenClassification
from params import args
from model_task3 import Model
import os


class Dataset(torch.utils.data.Dataset):

    def __init__(self, json_file, label_file, task1_file, task2_file, tokenizer, for_test=False):
        aeda_chars = [".", ";", "?", ":", "!", ",", "，", "。"]
        self.for_test = for_test
        self.tokenizer = tokenizer
        with codecs.open(json_file, 'r', encoding='utf8') as f:
            self.all_data = json.load(f)
        with codecs.open(label_file, 'r', encoding='utf8') as f:
            self.ori_labels = json.load(f)
        with codecs.open(task1_file, 'r', encoding='utf8') as f:
            self.task1_data = json.load(f)
        with codecs.open(task2_file, 'r', encoding='utf8') as f:
            self.task2_data = json.load(f)
        self.idx2label = []
        for line in self.ori_labels:
            for fes in line["fes"]:
                if fes["fe_name"] not in self.idx2label:
                    self.idx2label.append(fes["fe_name"])
        self.label2idx = {}
        for i in range(len(self.idx2label)):
            self.label2idx[self.idx2label[i]] = i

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

        # Build sentence_id→frame_label mapping from Task 1 output
        self.sent2frame = {}
        for item in self.task1_data:
            self.sent2frame[item[0]] = self.frame2idx.get(item[1], 0)

        self.data_dict = {}
        for line in self.all_data:
            text = line["text"]
            target = [line["target"][-1]["start"] + 1, line["target"][-1]["end"] + 1]
            self.data_dict[line["sentence_id"]] = {"text": text, "target": target}

        # Build per-argument data
        self.data = []
        for line in self.task2_data:
            text = self.data_dict[line[0]]["text"]
            target = self.data_dict[line[0]]["target"]
            if line[2] + 1 < target[0]:
                label_idx = [line[1] + 1, line[2] + 1]
            elif line[1] + 1 > target[1]:
                label_idx = [line[1] + 3, line[2] + 3]
            self.data.append({
                'text': text,
                "label_idx": label_idx,
                "sentence_id": line[0],
                "target": target,
                "ori_target": [line[1], line[2]]
            })

        # Group by sentence_id
        self.sent_arg_groups = {}
        for idx, item in enumerate(self.data):
            sid = item["sentence_id"]
            if sid not in self.sent_arg_groups:
                self.sent_arg_groups[sid] = []
            self.sent_arg_groups[sid].append(idx)
        self.sentence_ids = list(self.sent_arg_groups.keys())

        self.num_labels = len(self.idx2label)

    def __len__(self):
        return len(self.sentence_ids)

    def __getitem__(self, item):
        sid = self.sentence_ids[item]
        arg_indices = self.sent_arg_groups[sid]

        input_ids_list = []
        attention_mask_list = []
        label_idx_list = []
        ori_target_list = []
        frame_label = self.sent2frame.get(sid, 0)

        d1_text = self.data[arg_indices[0]]['text']
        data = self.tokenizer.encode_plus(list(d1_text))
        base_input_ids = data.data['input_ids']
        base_attn_mask = data.data['attention_mask']

        for idx in arg_indices:
            d1 = self.data[idx]
            input_ids = list(base_input_ids)
            attention_mask = list(base_attn_mask)
            target = list(d1["target"])
            label_idx = d1["label_idx"]

            # trigger markers
            input_ids = input_ids[0: target[0]] + [1] + input_ids[target[0]: target[1] + 1] + [2] + input_ids[target[1] + 1:]
            attention_mask = attention_mask + [1, 1]

            # argument markers
            unused3_id = self.tokenizer.convert_tokens_to_ids('[unused3]')
            unused4_id = self.tokenizer.convert_tokens_to_ids('[unused4]')
            input_ids = input_ids[:label_idx[1] + 1] + [unused4_id] + input_ids[label_idx[1] + 1:]
            attention_mask = attention_mask[:label_idx[1] + 1] + [1] + attention_mask[label_idx[1] + 1:]
            input_ids = input_ids[:label_idx[0]] + [unused3_id] + input_ids[label_idx[0]:]
            attention_mask = attention_mask[:label_idx[0]] + [1] + attention_mask[label_idx[0]:]

            if label_idx[1] < target[0]:
                target = [target[0] + 2, target[1] + 2]

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            label_idx_list.append(label_idx)
            ori_target_list.append(d1["ori_target"])

        return input_ids_list, attention_mask_list, label_idx_list, sid, ori_target_list, frame_label


def collate_fn(data, device=None):
    batch_input_ids = []
    batch_attn_mask = []
    batch_target = []
    batch_sid = []
    batch_ori_target = []
    batch_frames = []

    for d in data:
        batch_input_ids.append(d[0])
        batch_attn_mask.append(d[1])
        batch_target.append(d[2])
        batch_sid.append(d[3])
        batch_ori_target.append(d[4])
        batch_frames.append(d[5])

    return batch_input_ids, batch_attn_mask, batch_target, batch_sid, batch_ori_target, batch_frames


def test(model, val_loader):
    model.eval()
    idx2label = val_loader.dataset.idx2label
    predicts = []
    with torch.no_grad():
        for step, batch in tqdm(enumerate(val_loader), total=len(val_loader), desc='eval'):
            input_ids_list, attention_mask_list, target, sentence_id, ori_target, frame_label = batch

            output = model(input_ids_list=input_ids_list, attention_mask_list=attention_mask_list,
                           target=target, labels=None, frame_label=frame_label,
                           device=device, for_test=True)
            logits = output["logits"]
            pred = torch.argmax(F.softmax(logits, dim=-1), dim=-1)

            # Map predictions back to per-argument format
            idx = 0
            for b in range(len(sentence_id)):
                sid = sentence_id[b]
                n_args = len(target[b])
                for a in range(n_args):
                    start, end = ori_target[b][a]
                    predicts.append([sid, start, end, idx2label[pred[idx].item()]])
                    idx += 1

    data_json = json.dumps(predicts, indent=1, ensure_ascii=False)
    with open('dataset/B_task3_test.json', 'w', encoding='utf8', newline='\n') as f:
        f.write(data_json)


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roberta_path = './chinese_roberta_wwm_ext'
    if os.path.isdir(roberta_path) and os.path.exists(os.path.join(roberta_path, 'pytorch_model.bin')):
        config_file = os.path.join(roberta_path, 'config.json')
        vocab_file = os.path.join(roberta_path, 'vocab.txt')
    else:
        config_file = args.config_file
        vocab_file = args.vocab_file

    tokenizer = BertTokenizer(vocab_file=vocab_file, do_lower_case=True)

    test_dataset = Dataset("./dataset/cfn-test-B.json",
                            "./dataset/frame_info.json",
                            "./dataset/B_task1_test.json",
                            "./dataset/B_task2_test.json",
                            tokenizer)

    config = BertConfig.from_json_file(config_file)
    config.num_labels = test_dataset.num_labels
    config.num_frames = test_dataset.num_frames
    config.frame_role_mask = test_dataset.frame_role_mask
    model = Model(config)
    state = torch.load("saves/model_task3_best.bin", map_location='cpu')
    msg = model.load_state_dict(state, strict=False)
    model = model.to(device)

    test_loader = DataLoader(
        batch_size=args.batch_size,
        dataset=test_dataset,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_fn, device=device),
        drop_last=False
    )
    test(model, test_loader)
