def readf(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def quick_dir(file):
    import os
    import os.path as osp

    os.makedirs(osp.dirname(file), exist_ok=True)


def get_detokenizer(lan):
    detokenizer = lambda lst: " ".join(lst)
    no_space_detokenizer = lambda lst: "".join(lst)
    if lan in ("zho", "jpn", "tha", "kor"):
        detokenizer = no_space_detokenizer
    return detokenizer


def read_samples(lines):
    mergef = lambda lst: " ".join(lst)
    list_samples = []
    for sentence in lines:
        w_list = []
        label_list = []
        ent_list = []
        tmp_ent = {"cnt": [], "type": None, "idx_set": []}
        tokens = [x.split()[0] for x in sentence.strip().split("\n")]
        labels = [x.split()[-1] for x in sentence.strip().split("\n")]

        for sidx, (word, tag) in enumerate(zip(tokens, labels)):
            w_list.append(word)
            label_list.append(tag)
            if len(tmp_ent["cnt"]) == 0 and tag.startswith("B-"):
                tmp_ent["cnt"].append(word)
                tmp_ent["type"] = tag[2:]
                tmp_ent["idx_set"].append(sidx)
            elif tag.startswith("I-"):
                tmp_ent["cnt"].append(word)
                tmp_ent["idx_set"].append(sidx)
            elif tag.startswith("B-"):
                tmp_ent["cnt"] = mergef(tmp_ent["cnt"])  # to entities
                ent_list.append(tmp_ent)
                tmp_ent = {"cnt": [word], "type": tag[2:], "idx_set": [sidx]}
            elif tag.startswith("O"):
                if len(tmp_ent["cnt"]) > 0:
                    tmp_ent["cnt"] = mergef(tmp_ent["cnt"])  # to entities
                    ent_list.append(tmp_ent)
                tmp_ent = {"cnt": [], "type": None, "idx_set": []}

        if len(tmp_ent["cnt"]) > 0:
            tmp_ent["cnt"] = mergef(tmp_ent["cnt"])  # to entities
            ent_list.append(tmp_ent)

        w_list = mergef(w_list)
        trigger_list = []
        for x in ent_list:
            trigger_list.append(
                {
                    "event_trigger": x["cnt"],
                    "event_type": x["type"],
                    "event_idxs": x["idx_set"],
                }
            )

        format_sample = {"event": trigger_list, "tokens": tokens}
        list_samples.append(format_sample)
    return list_samples


def check_consecutive(l):
    return sorted(l) == list(range(min(l), max(l) + 1))


def match_align_label(
    src_idxs,
    tgt_idxs,
    src_label_idxs,
    src_label_types,
    align_lines,
    match_mode="aggregated",
):
    placeholder = ["O"] * len(tgt_idxs)
    tgt_label_idxs = []

    default_refusal = [" ".join(placeholder), []]
    refusal_set = [None, None]

    if len(src_label_types) == 0:
        return default_refusal 
    if len(tgt_idxs) == 0:
        return refusal_set
    if len(align_lines.strip()) == 0:
        return refusal_set
    src_to_tgt = {k: set() for k in src_idxs}
    for pair in align_lines.split():
        a1, a2 = pair.split("-")
        a1, a2 = int(a1), int(a2)
        src_to_tgt[a1].add(a2)

    continuous_set = set()

    if match_mode == "unique":
        for src_span, src_type in zip(src_label_idxs, src_label_types):
            sublist = list()
            for i_idx, idx in enumerate(src_span):
                sub_tgt_idxs = src_to_tgt[idx]

                if len(sub_tgt_idxs) != 1:
                    return refusal_set
                sub_tgt_idxs = sub_tgt_idxs.pop()

                if sub_tgt_idxs in continuous_set:
                    return refusal_set
                continuous_set.add(sub_tgt_idxs)
                sublist.append(sub_tgt_idxs)

            if not check_consecutive(sublist):
                return refusal_set

            assert len(sublist) == len(set(sublist))
            placeholder[min(sublist) : max(sublist) + 1] = [f"B-{src_type}"] + [
                f"I-{src_type}"
            ] * (len(sublist) - 1)
    else:
        for src_span, src_type in zip(src_label_idxs, src_label_types):
            sublist = set()
            for i_idx, idx in enumerate(src_span):
                sub_tgt_idxs = src_to_tgt[idx]
                if len(sub_tgt_idxs) == 0:
                    continue
                sublist.update(sub_tgt_idxs)

            if len(sublist) == 0:
                return refusal_set
            if len(continuous_set & sublist) > 0:
                return refusal_set
            continuous_set.update(sublist)
            sublist = sorted(list(sublist))
            if not check_consecutive(sublist):
                return refusal_set
            tgt_label_idxs.append([src_span, sublist, src_type])  # store labels
            placeholder[min(sublist) : max(sublist) + 1] = [f"B-{src_type}"] + [
                f"I-{src_type}"
            ] * (len(sublist) - 1)

    return " ".join(placeholder), tgt_label_idxs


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


def main(
    convert_path=None,
    align_path=None,
    out_path=None,
    match_mode="aggregated",
):
    quick_dir(out_path)
    convert_lines = get_jsonlines(convert_path)

    src_lan, tgt_lan, split = convert_path.split("/")[-1].split(".")[0].split("_")
    src_mergef = get_detokenizer(src_lan)
    tgt_mergef = get_detokenizer(tgt_lan)

    src_lines = [x["bio_src"] for x in convert_lines]
    src_lines = read_samples(src_lines)
    assert len(src_lines) == len(convert_lines)
    toked_src_data = [x["tokens"] for x in src_lines]
    src_label_idxs = [[y["event_idxs"] for y in x["event"]] for x in src_lines]
    src_label_types = [[y["event_type"] for y in x["event"]] for x in src_lines]

    toked_tgt_data = [
        [xx.split("\t")[0] for xx in x["bio_tgt"].split("\n")] for x in convert_lines
    ]

    align_lines = readf(align_path).split("\n")
    assert len(toked_src_data) == len(toked_tgt_data) == len(align_lines), (
        len(toked_src_data),
        len(toked_tgt_data),
        len(align_lines),
    )

    output_pairs = []
    nah_infos = []

    for lidx in range(len(toked_tgt_data)):
        args = dict(
            src_idxs=list(range(len(toked_src_data[lidx]))),
            tgt_idxs=list(range(len(toked_tgt_data[lidx]))),
            src_label_idxs=src_label_idxs[lidx],
            src_label_types=src_label_types[lidx],
            align_lines=align_lines[lidx],
            match_mode=match_mode,
        )
        tgt_token_seq, pair_label_idxs = match_align_label(**args)
        tgt_token_seq = tgt_token_seq if tgt_token_seq else ""
        output_pairs.append(tgt_token_seq)
        nah_infos.append(pair_label_idxs)

    toked_txts = []
    label_seqs = []
    entity_transition_dict = []
    selected_indices = []
    for idx, (x, y, x_src, set_connect) in enumerate(
        zip(toked_tgt_data, output_pairs, toked_src_data, nah_infos)
    ):
        if len(y) == 0:
            continue
        y = y.split()
        toked_txts.append(x)
        label_seqs.append(y)
        selected_indices.append(idx)
        x_tgt = x
        sp_connect = []

        set_connect = sorted(set_connect, key=lambda x: int(x[2]))
        for span_idx_src, span_idx_tgt, _ in set_connect:
            span_txt_src = src_mergef([x_src[ii] for ii in span_idx_src])
            span_txt_tgt = tgt_mergef([x_tgt[ii] for ii in span_idx_tgt])
            sp_connect.append([span_txt_src, span_txt_tgt])
        entity_transition_dict.append(sp_connect)

    non_blank_entity_dict = []
    assert (
        len(entity_transition_dict)
        == len(selected_indices)
        == len(toked_txts)
        == len(label_seqs)
    )
    for i1, i2, i3, i4 in zip(
        entity_transition_dict, selected_indices, toked_txts, label_seqs
    ):
        if len(i1) != 0:
            detoked_tgt_bio_list = []
            for seq_word, label_word in zip(i3, i4):
                detoked_tgt_bio = "{}\t{}".format(*([seq_word] + [label_word]))
                detoked_tgt_bio_list.append(detoked_tgt_bio)
            detoked_tgt_bio_list = "\n".join(detoked_tgt_bio_list)

            non_blank_entity_dict.append(
                {
                    "idx": i2,
                    "predicted_detoked_convert": i1,
                    "bio_tgt_predicted": detoked_tgt_bio_list,
                }
            )

    quick_dir(out_path)
    dump_jsonlines(non_blank_entity_dict, out_path)
    print(f"Wrote to {out_path}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
