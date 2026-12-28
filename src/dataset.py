import itertools
import random as rnd
from typing import List, Optional

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer

delimited = "\t\t"


class SpanTokenDataset:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        lines_src: List[str],
        lines_tgt: List[str],
        gold_lines: Optional[List[str]] = None,
        context_sep: Optional[str] = " [SPAN_SEP] ",
        do_inference: Optional[bool] = False,
        args=None,
        lines_lans=None,
        list_lan_ids=None,
    ):
        self.context_sep = context_sep
        self.tokenizer = tokenizer
        self.do_inference = do_inference

        self.lines_src = lines_src
        self.lines_tgt = lines_tgt
        self.gold_lines = gold_lines
        self.lines_lans = lines_lans
        self.list_lan_ids = list_lan_ids
        self.prepare(lines_src, lines_tgt, gold_lines)
        self.args = args

        self.idx_unique_set = set(range(len(self.gold_lines)))

    def prepare(self, lines_src, lines_tgt, gold_lines):
        self.sample_mapping = []
        self.span_mapping = []

        for idx in range(len(gold_lines)):
            spans = gold_lines[idx]
            self.sample_mapping.extend([idx] * len(spans))
            self.span_mapping.extend(list(range(len(spans))))

        assert len(self.sample_mapping) == len(self.span_mapping)

    def __len__(self):
        return len(self.sample_mapping)

    def reverse_pair(self, line_src, line_tgt, span_to_project, lan_src, lan_tgt):
        sw_line_src = line_tgt
        sw_line_tgt = line_src
        assert len(span_to_project) == 4
        sw_span_to_project = []
        sw_span_to_project = span_to_project[2:] + span_to_project[:2]
        lan_src, lan_tgt = [lan_tgt, lan_src]
        return sw_line_src, sw_line_tgt, sw_span_to_project, lan_src, lan_tgt

    def negative_pair(self, item):
        sample_idx = self.sample_mapping[item]
        sample_span_idx = self.span_mapping[item]
        span_to_project = self.gold_lines[sample_idx][sample_span_idx]
        negative_idx = rnd.choice(tuple(self.idx_unique_set - {sample_idx}))

        line_src = self.lines_src[sample_idx]
        line_tgt = self.lines_tgt[negative_idx]
        refined_span_to_project = span_to_project[:2] + [-1, -1]

        lan_src, _ = self.lines_lans[sample_idx]
        _, lan_tgt = self.lines_lans[negative_idx]

        return line_src, line_tgt, refined_span_to_project, lan_src, lan_tgt

    def __getitem__(self, item):
        sample_idx = self.sample_mapping[item]
        sample_span_idx = self.span_mapping[item]

        line_src = self.lines_src[sample_idx]
        line_tgt = self.lines_tgt[sample_idx]
        span_to_project = self.gold_lines[sample_idx][sample_span_idx]

        if not self.do_inference:
            lan_src, lan_tgt = self.lines_lans[sample_idx]

            if (
                self.args.reverse_flip_ratio > 0
                and rnd.uniform(0, 1) < self.args.reverse_flip_ratio
            ):
                line_src, line_tgt, span_to_project, lan_src, lan_tgt = (
                    self.reverse_pair(
                        line_src, line_tgt, span_to_project, lan_src, lan_tgt
                    )
                )

            if (
                self.args.negative_flip_ratio > 0
                and rnd.uniform(0, 1) < self.args.negative_flip_ratio
            ):
                line_src, line_tgt, span_to_project, lan_src, lan_tgt = (
                    self.negative_pair(item)
                )

            common_lan = list(set([lan_src, lan_tgt]) - {"eng_Latn"})
            assert len(common_lan) == 1
            lan_group_id = self.list_lan_ids.index(common_lan[0])


        sent_src, sent_tgt = (
            line_src.strip().split(delimited),
            line_tgt.strip().split(delimited),
        )

        source_span_x1, source_span_x2 = span_to_project[:2]
        example = (
            sent_src[:source_span_x1]
            + [self.context_sep]
            + sent_src[source_span_x1:source_span_x2]
            + [self.context_sep]
            + sent_src[source_span_x2:]
        )

        token_src, token_tgt = (
            [self.tokenizer.tokenize(word) for word in example],
            [self.tokenizer.tokenize(word) for word in sent_tgt],
        )
        wid_src, wid_tgt = (
            [self.tokenizer.convert_tokens_to_ids(x) for x in token_src],
            [self.tokenizer.convert_tokens_to_ids(x) for x in token_tgt],
        )

        input_ids_src = self.tokenizer.prepare_for_model(
            list(itertools.chain(*wid_src)),
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )["input_ids"]
        input_ids_tgt = self.tokenizer.prepare_for_model(
            list(itertools.chain(*wid_tgt)),
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )["input_ids"][1:]

        bpe2word_map_tgt = []
        for i, word_list in enumerate(token_tgt):
            bpe2word_map_tgt += [i for _ in word_list]
        bpe2word_map_tgt = torch.tensor(
            bpe2word_map_tgt[: len(input_ids_tgt) - 1] + [-1]
        )
        bpe2word_map_src = torch.ones_like(input_ids_src) * -1

        input_ids = torch.cat((input_ids_src, input_ids_tgt), axis=-1)[:512]
        labels_src = torch.ones_like(input_ids_src) * -100
        labels_tgt = torch.zeros_like(input_ids_tgt)

        source_span_x1, source_span_x2 = span_to_project[:2]
        target_span_x1, target_span_x2 = span_to_project[2:4]

        for wtgt in range(target_span_x1, target_span_x2 + 1):
            labels_tgt[:] = torch.where(bpe2word_map_tgt == wtgt, 1, labels_tgt[:])

        labels = torch.cat((labels_src, labels_tgt), 0)
        if input_ids[-1] == self.tokenizer.eos_token_id:
            labels[-1] = -100
        bpe2word_map = torch.cat((bpe2word_map_src, bpe2word_map_tgt))

        if self.do_inference:
            bundle = {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "labels": labels,
                "bpe2word_map": bpe2word_map,
                "span_to_project": span_to_project,
                "sample_idx": sample_idx,
                "sample_span_idx": sample_span_idx,
            }

        else:
            bundle = {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels[:512],
                "lan_group_id": lan_group_id,
            }

        return bundle

    def collate_fn_span(self, examples):
        if self.do_inference:
            return self.eval_collate_fn_span(examples)
        else:
            return self.train_collate_fn_span(examples)

    def eval_collate_fn_span(self, examples):
        input_ids = [x["input_ids"] for x in examples]
        attention_mask = [x["attention_mask"] for x in examples]

        meta_dict = dict()
        keys = {"bpe2word_map", "sample_idx", "sample_span_idx", "span_to_project"}
        for k in keys:
            meta_dict[k] = []
            for x in examples:
                meta_dict[k].append(x[k])

        input_ids = pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)

        return {"input_ids": input_ids, "attention_mask": attention_mask, **meta_dict}

    def train_collate_fn_span(self, examples):
        input_ids = [x["input_ids"] for x in examples]
        attention_mask = [torch.tensor(x["attention_mask"]) for x in examples]
        labels = [x["labels"] for x in examples]

        input_ids = pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)
        labels = pad_sequence(labels, batch_first=True, padding_value=-100)

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if self.args.group_dro:
            lan_group_id = torch.tensor([x["lan_group_id"] for x in examples])
            batch["lan_group_id"] = lan_group_id

        return batch
