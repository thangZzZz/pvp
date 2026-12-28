from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel


def readf(path, no_strip=False):
    with open(path, "r", encoding="utf-8") as f:
        d = f.read()
    if no_strip:
        return d
    return d.strip()


def writef(content, path):
    # Override existing contents
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


import jsonlines  


def get_jsonlines(path):
    data = []
    with jsonlines.open(path) as reader:
        for obj in reader:
            data.append(obj)
    return data


def dump_jsonlines(data, output_jsonl_path):
    # jsonl file
    with jsonlines.open(output_jsonl_path, mode="w") as writer:
        for p in data:
            writer.write(p)


def extract_alignment(l_src, l_tgt):
    nah_src = dict()
    for idl, line in enumerate(l_src.split("\n")):
        tok, tag = line.split("\t")
        if tag == "O":
            continue
        tag = int(tag.split("-")[1])
        if tag not in nah_src:
            nah_src[tag] = []
        nah_src[tag].append(idl)

    nah_tgt = dict()
    for idl, line in enumerate(l_tgt.split("\n")):
        tok, tag = line.split("\t")
        if tag == "O":
            continue
        tag = int(tag.split("-")[1])
        if tag not in nah_tgt:
            nah_tgt[tag] = []
        nah_tgt[tag].append(idl)

    assert set(nah_src.keys()) == set(nah_tgt.keys())

    for tag in nah_src:
        nah_src[tag] = [min(nah_src[tag]), max(nah_src[tag])]
        nah_tgt[tag] = [min(nah_tgt[tag]), max(nah_tgt[tag])]

    nah_combined = []
    for kidx in range(len(nah_src)):
        nah_combined.append(nah_src[kidx] + nah_tgt[kidx])

    return nah_combined


def extract_alignment_infer(l_src):
    nah_src = dict()
    for idl, line in enumerate(l_src.split("\n")):
        tok, tag = line.split("\t")
        if tag == "O":
            continue
        tag = int(tag.split("-")[1])
        if tag not in nah_src:
            nah_src[tag] = []
        nah_src[tag].append(idl)

    for tag in nah_src:
        nah_src[tag] = [min(nah_src[tag]), max(nah_src[tag])]

    nah_combined = []
    for kidx in range(len(nah_src)):
        nah_combined.append(nah_src[kidx] + [0, 0])  # placeholder

    return nah_combined


def load_files(ppath: str, infer_mode=False):
    """
    Load source, target, and gold alignment files.

    Parameters:
        path (str):
            The base path to the files. The function expects files with extensions .src, .tgt, and .talp.

    Returns:
        Tuple of lists containing lines from the source, target, and gold alignment files, respectively.
    """

    data = get_jsonlines(ppath)
    lines_src = []
    lines_tgt = []
    lines_golds = []
    lines_lans = []
 
    delimited = "\t\t"

    for lin in data[:]:
        l_src = lin["bio_src"]

        if not infer_mode:
            l_tgt = lin["idx_bio_tgt_predicted"]
            gold_pairs = extract_alignment(l_src, l_tgt)
        else:
            l_tgt = lin["bio_tgt"]
            gold_pairs = extract_alignment_infer(l_src)

        l_src = [x.split("\t")[0] for x in l_src.split("\n")]
        l_src = delimited.join(l_src)
        l_tgt = [x.split("\t")[0] for x in l_tgt.split("\n")]
        l_tgt = delimited.join(l_tgt)

        lines_src.append(l_src)
        lines_tgt.append(l_tgt)
        lines_golds.append(gold_pairs)
        lines_lans.append([lin["lan_src"], lin["lan_tgt"]])

    return lines_src, lines_tgt, lines_golds, lines_lans


def calc_metrics(current_preds, gold_pairs):
    total_val = 0
    for idx in range(len(gold_pairs)):
        tgt_pair = gold_pairs[idx][2:4]
        tgt_pair = set(range(tgt_pair[0], tgt_pair[1] + 1))
        metric_val = 1
        for tgt_idx in tgt_pair:
            if (idx, tgt_idx) not in current_preds:
                metric_val = 0
        for tgt_idx_inst in current_preds:
            if tgt_idx_inst[0] == idx and tgt_idx_inst[1] not in tgt_pair:
                metric_val = 0
        total_val += metric_val

    accuracy = total_val / len(gold_pairs)
    return accuracy


@torch.no_grad
def evaluation_span_bidirectional_batched(
    dataloader: DataLoader,
    model: PreTrainedModel,
    threshold: float,
    infer_mode=False,
    device="cuda",
):
    model.eval()
    softmax = nn.Softmax(dim=-1)
    sigmoid = nn.Sigmoid()

    meta_dict = dict()
    keys = ["bpe2word_map", "sample_idx", "sample_span_idx", "span_to_project", "probs"]
    for k in keys:
        meta_dict[k] = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        if logits.shape[2] == 2:
            probs = softmax(logits)[:, :, 1]
        else:
            probs = sigmoid(logits)[:, :, 0]

        tmp_ranking = [[] for _ in range(probs.shape[0])]
        probs = torch.nonzero(probs > threshold).tolist()
        for _x, _y in probs:
            tmp_ranking[_x].append(_y)
        batch["probs"] = tmp_ranking
        for k in keys:
            meta_dict[k].extend(batch[k])

    full_samples = [
        {k: meta_dict[k][idx] for k in keys}
        for idx in range(len(meta_dict["sample_idx"]))
    ]
    idx2sample = defaultdict(list)
    for x in full_samples:
        idx2sample[x["sample_idx"]].append(x)

    list_sample_idxs = sorted(list(idx2sample.keys()))
    assert list_sample_idxs == list(range(len(list_sample_idxs)))
    for k in list_sample_idxs:
        idx2sample[k] = sorted(idx2sample[k], key=lambda x: x["sample_span_idx"])
        list_span_idxs = [x["sample_span_idx"] for x in idx2sample[k]]
        assert list_span_idxs == list(range(len(list_span_idxs)))

    hypothesis = []
    total_metrics = []
    for idx in list_sample_idxs:
        count = 0
        sample_preds = defaultdict(list)
        sample_list = idx2sample[idx]
        probs = [x["probs"] for x in sample_list]
        bpe2word_map = sample_list[0]["bpe2word_map"].tolist()

        if len(sample_list) > 1:
            assert all(
                torch.equal(x["bpe2word_map"], y["bpe2word_map"])
                for x, y in zip(sample_list[:], sample_list[1:])
            ), sample_list

        for index, sentence_probs in enumerate(probs):
            index = count + index
            for word_number in sentence_probs:
                if word_number >= len(bpe2word_map):
                    break  # padding
                tgt = bpe2word_map[word_number]
                if tgt != -1:
                    sample_preds[(index, tgt)].append(threshold + 0.1)  # placeholder

        current_preds = set(sample_preds.keys())
        gold_pairs = [x["span_to_project"] for x in sample_list]

        if not infer_mode:
            accuracy = calc_metrics(current_preds, gold_pairs)
            total_metrics.append(accuracy)
        else:
            # convert span_idx to word_idx
            tmp_preds = set()
            for s_idx, t_idx in current_preds:
                ss_idx = set(range(gold_pairs[s_idx][0], gold_pairs[s_idx][1] + 1))
                for mini_ss_idx in ss_idx:
                    tmp_preds.add((mini_ss_idx, t_idx))
            current_preds = tmp_preds
            hypothesis.append(current_preds)

    if not infer_mode:
        from statistics import mean

        total_metrics = mean(total_metrics)
        return total_metrics
    else:
        string_hypothesis = [
            " ".join(["{}-{}".format(x, y) for x, y in sorted(list(hypo))])
            for hypo in hypothesis
        ]
        string_hypothesis = "\n".join(string_hypothesis)
        return string_hypothesis
