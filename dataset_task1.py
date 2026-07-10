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
        self.label2idx = {}
        for i, line in enumerate(self.ori_labels):
            self.idx2label.append(line["frame_name"])
            self.label2idx[line["frame_name"]] = i

        self.num_labels = len(self.idx2label)
        pass

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, item):
        d1 = self.all_data[item]
        data = self.tokenizer.encode_plus(list(d1['text']))
        input_ids = data.data['input_ids']
        attention_mask = data.data['attention_mask']

        # 改进二：在 trigger 两侧插入 [unused1]/[unused2] 标记
        target_start = d1["target"][-1]["start"] + 1  # +1 对齐 [CLS]
        target_end = d1["target"][-1]["end"] + 1
        unused1_id = self.tokenizer.convert_tokens_to_ids('[unused1]')
        unused2_id = self.tokenizer.convert_tokens_to_ids('[unused2]')

        # 先插结束标记（不影响 start/end），再插开始标记
        input_ids = input_ids[:target_end + 1] + [unused2_id] + input_ids[target_end + 1:]
        attention_mask = attention_mask[:target_end + 1] + [1] + attention_mask[target_end + 1:]
        input_ids = input_ids[:target_start] + [unused1_id] + input_ids[target_start:]
        attention_mask = attention_mask[:target_start] + [1] + attention_mask[target_start:]

        target = [target_start + 1, target_end + 1]
        label = self.label2idx[d1["frame"]]
        sentence_id = d1["sentence_id"]

        return input_ids, attention_mask, target, label, sentence_id


if __name__ == '__main__':
    tokenizer = BertTokenizer(
        vocab_file='./chinese_bert_wwm_ext/vocab.txt',
        do_lower_case=True)
    dataset = Dataset("./dataset/cfn-train.json",
                      "./dataset/frame_info.json",
                      tokenizer=tokenizer)

    dataset[0]




