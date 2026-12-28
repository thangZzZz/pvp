import os
import os.path as osp
from os import listdir as ls
from os.path import join

import numpy as np


def readf(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()
    

def quick_dir(file):
    import os
    import os.path as osp

    os.makedirs(osp.dirname(file), exist_ok=True)


def get_file_name_wo_ext(file):
    # remove file extension
    from pathlib import Path

    return Path(file).stem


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


def write_csv(rows, save_path):
    quick_dir(save_path)
    import csv

    with open(save_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(rows)


def calc_exact_match(pred_data, gt_data, prec=False):
    total_score = 0.0
    calc_func = lambda str1, str2: int(str1.strip() == str2.strip())

    for pred_line in pred_data:
        stat_score = 1
        idx = pred_line["idx"]
        pred_convert = pred_line["predicted_detoked_convert"]
        gt_convert = gt_data[idx]["detoked_convert"]
        assert len(pred_convert) == len(gt_convert)
        for pred_span_pair, gt_span_pair in zip(pred_convert, gt_convert):
            assert pred_span_pair[0] == gt_span_pair[0], (
                pred_span_pair,
                gt_span_pair,
                pred_line,
                gt_data[idx],
            )   
            stat_score *= calc_func(pred_span_pair[1], gt_span_pair[1])
        total_score += stat_score

    if not prec:
        final_score = total_score / len(gt_data)
    else:
        final_score = total_score / len(pred_data)
    return final_score


def calc_soft_match(pred_data, gt_data, prec=False):
    from string2string.distance import LevenshteinEditDistance

    total_score = 0.0
    soft_distance = LevenshteinEditDistance()
    calc_func = lambda str1, str2: 1 - soft_distance.compute(str1, str2) / (
        max(len(str1), len(str2))
    )

    for pred_line in pred_data:
        stat_score = 1
        idx = pred_line["idx"]
        pred_convert = pred_line["predicted_detoked_convert"]
        gt_convert = gt_data[idx]["detoked_convert"]
        assert len(pred_convert) == len(gt_convert)
        for pred_span_pair, gt_span_pair in zip(pred_convert, gt_convert):
            assert pred_span_pair[0] == gt_span_pair[0], (pred_line, gt_data[idx])
            stat_score *= calc_func(pred_span_pair[1], gt_span_pair[1])

        total_score += stat_score

    if not prec:
        final_score = total_score / len(gt_data)
    else:
        final_score = total_score / len(pred_data)
    return final_score


def main(
    super_root="outputs/infer/final",
    data_root="data",
    data_id="exp",
    method_id=None,
    override=False,
    warn_on_missing=False,
    **kwargs,
):
    assert len(kwargs) == 0, kwargs
    data_root = join(data_root, data_id)
    output_root = join(super_root, data_id)
    result_root = join(super_root, "eval_results_complete", data_id)
    if method_id is None:
        method_list = ls(output_root)
    else:
        method_list = [method_id]
    ds2mean = dict()
    ds2len = dict()

    header_row = [
        "Dataset",
        "Lan",
        "#Lines",
        "#PrRate",
        "Exact-Match",
        "Soft-Match",
        "Exact-Precision",
    ]

    r2d = lambda x: round(x, 2)
    for method_id in method_list:
        result_path = join(result_root, f"{method_id}.csv")
        if not override and os.path.isfile(result_path):
            continue
        single_rows = [
            header_row,
        ]
        for ds in ls(data_root):
            ds2mean[ds] = dict()
            ds2len[ds] = 0

            for lan_file in ls(join(data_root, ds)):
                src_lan, tgt_lan, split = get_file_name_wo_ext(lan_file).split("_")

                if split != "test":
                    continue

                gt_path = join(data_root, ds, lan_file)
                gt_data = get_jsonlines(gt_path)

                pred_path = join(output_root, method_id, ds, lan_file)

                if not osp.exists(pred_path):
                    if warn_on_missing:
                        print("MISSING {}".format(pred_path))
                    continue
 
                pred_data = get_jsonlines(pred_path)

                if len(pred_data) == 0:
                    exact_f1 = soft_f1 = exact_f1_prec = -101
                else:
                    exact_f1 = calc_exact_match(pred_data, gt_data) * 1e2
                    soft_f1 = calc_soft_match(pred_data, gt_data) * 1e2
                    exact_f1_prec = (
                        calc_exact_match(pred_data, gt_data, prec=True) * 1e2
                    )

                prj_rate = r2d(1e2 * len(pred_data) / len(gt_data))

                ds2mean[ds][tgt_lan] = [prj_rate, exact_f1, soft_f1, exact_f1_prec]
                tmp_row = [
                    ds,
                    tgt_lan,
                    len(gt_data),
                    prj_rate,
                    r2d(exact_f1),
                    r2d(soft_f1),
                    r2d(exact_f1_prec),
                ]
                single_rows.append(tmp_row)
                ds2len[ds] += len(gt_data)

        for ds in ls(data_root):
            triplet = [ds2mean[ds][k] for k in ds2mean[ds]]
            if len(triplet) == 0:
                continue
            triplet = np.array(triplet).mean(axis=0).tolist()
            triplet = [r2d(xx) for xx in triplet]
            tmp_row = [ds, "all", ds2len[ds], *triplet]
            single_rows.append(tmp_row)

        quick_dir(result_path)
        write_csv(single_rows, result_path)
        print(f"Wrote to {result_path}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
