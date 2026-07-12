#!/usr/bin/python3

import os
from functools import partial
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AdamW
from transformers import BertConfig, BertTokenizer, BertForTokenClassification
from dataset_task3 import Dataset
from params import args
from model_task3 import Model
from utils import FGM, warmup_linear, add_noisy_tune
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime


def collate_fn(data, device=None):
    """Sentence-level collation for inter-argument attention."""
    batch_input_ids = []
    batch_attn_mask = []
    batch_target = []
    batch_labels = []
    batch_frames = []

    for d in data:
        batch_input_ids.append(d[0])
        batch_attn_mask.append(d[1])
        batch_target.append(d[2])
        batch_labels.append(d[3])
        batch_frames.append(d[5])

    return batch_input_ids, batch_attn_mask, batch_target, batch_labels, batch_frames


def eval(model, val_loader):
    model.eval()
    correct = 0.0
    total = 0.0
    with torch.no_grad():
        for step, batch in tqdm(enumerate(val_loader), total=len(val_loader), desc='eval'):
            input_ids_list, attention_mask_list, target, labels, frame_label = batch

            output = model(input_ids_list=input_ids_list, attention_mask_list=attention_mask_list,
                           target=target, labels=labels, frame_label=frame_label,
                           device=device, for_test=True)
            logits = output["logits"]
            pred = torch.argmax(F.softmax(logits, dim=-1), dim=-1)

            # Flatten labels for comparison
            all_lbl = []
            for lbls in labels:
                all_lbl.extend(lbls)
            labels_cat = torch.tensor(all_lbl, device=device).long()

            correct += (pred == labels_cat).sum().item()
            total += len(pred)

    return correct / (total + 1e-6)


def train(model, train_loader, val_loader, writer=None):
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in param_optimizer if not any(
            nd in n for nd in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in param_optimizer if any(
            nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]

    add_noisy_tune(model)

    total_steps = int(len(train_loader) * args.num_train_epochs /
                      args.accumulate_gradients)

    optimizer = AdamW(optimizer_grouped_parameters,
                      lr=args.lr)

    global_step = 0
    best_acc = 0.0
    for i_epoch in range(1, 1 + args.num_train_epochs):
        total_loss = 0.0
        iter_bar = tqdm(train_loader, total=len(train_loader), desc=f'epoch_{i_epoch} ')
        model.train()
        for step, batch in enumerate(iter_bar):
            global_step += 1

            input_ids_list, attention_mask_list, target, labels, frame_label = batch

            output = model(input_ids_list=input_ids_list, attention_mask_list=attention_mask_list,
                           target=target, labels=labels, frame_label=frame_label,
                           device=device)

            loss = output['loss']

            total_loss += loss.item()

            if (step + 1) % 1000 == 0:
                print(f'loss: {total_loss / (step + 1)}')
            if writer is not None and (step + 1) % 100 == 0:
                writer.add_scalar('train/loss', total_loss / (step + 1), global_step)
                writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if (step + 1) % args.accumulate_gradients == 0:
                lr_this_step = args.lr * \
                               warmup_linear(global_step / total_steps,
                                             args.warmup_proportion)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_this_step
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

        acc = eval(model, val_loader)
        if writer is not None:
            writer.add_scalar('val/accuracy', acc, i_epoch)
            writer.add_scalar('val/best_accuracy', best_acc, i_epoch)

        if acc > best_acc:
            print(f'saved! new best acc {acc}, ori_acc {best_acc}')
            best_acc = acc
            model_to_save = model.module if hasattr(model, 'module') else model
            os.makedirs('saves', exist_ok=True)
            torch.save(model_to_save.state_dict(), f'saves/model_task3_best.bin')
        else:
            print(f'current acc: {acc}')


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roberta_path = './chinese_roberta_wwm_ext'
    if os.path.isdir(roberta_path) and os.path.exists(os.path.join(roberta_path, 'pytorch_model.bin')):
        print('[INFO] Using RoBERTa-wwm-ext')
        config_file = os.path.join(roberta_path, 'config.json')
        vocab_file = os.path.join(roberta_path, 'vocab.txt')
        init_ckpt = os.path.join(roberta_path, 'pytorch_model.bin')
    else:
        print('[INFO] RoBERTa not found, using BERT-wwm-ext')
        config_file = args.config_file
        vocab_file = args.vocab_file
        init_ckpt = args.init_checkpoint

    tokenizer = BertTokenizer(vocab_file=vocab_file, do_lower_case=True)

    train_dataset = Dataset("./dataset/cfn-train.json", "./dataset/frame_info.json", tokenizer)
    dev_dataset = Dataset("./dataset/cfn-dev.json", "./dataset/frame_info.json", tokenizer)

    config = BertConfig.from_json_file(config_file)
    config.num_labels = train_dataset.num_labels
    config.num_frames = train_dataset.num_frames
    config.frame_role_mask = train_dataset.frame_role_mask
    model = Model(config)
    state = torch.load(init_ckpt, map_location='cpu')
    msg = model.load_state_dict(state, strict=False)
    model = model.to(device)

    train_loader = DataLoader(
        batch_size=args.batch_size,
        dataset=train_dataset,
        shuffle=True,
        num_workers=0,
        collate_fn=partial(collate_fn, device=device),
        drop_last=True
    )

    val_loader = DataLoader(
        batch_size=args.batch_size,
        dataset=dev_dataset,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_fn, device=device),
        drop_last=False
    )
    writer = SummaryWriter(f'runs/task3_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    train(model, train_loader, val_loader, writer=writer)
    writer.close()
