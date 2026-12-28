# PVP

Source code for **Towards Fast and Accurate Modeling for Cross-Lingual Label Projection**.

## Setup

```bash
pip install -r requirements.txt
```

## Build data

```bash
python -m src.data_utils.decrypt XIE2021/EXP_encrypted --out .
```

Data is encrypted to avoid literal contamination from web-crawled training corpora.

## Training

```bash
bash scripts/train.sh
```

## Inference and evaluation

Set `ckpt_file` and `language_file` in `scripts/infer.sh`, then run:

```bash
bash scripts/infer.sh
```

Scores are written to `outputs/infer/final/eval_results_complete/`.

## Citation

```bibtex
@inproceedings{le-etal-2026-towards,
    title = "Towards Fast and Accurate Modeling for Cross-Lingual Label Projection",
    author = "Le, Thang  and
      Nguyen, Huy Huu  and
      Luu, Anh Tuan  and
      Solorio, Thamar  and
      Nguyen, Thien Huu",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1817/",
    doi = "10.18653/v1/2026.acl-long.1817",
    pages = "39175--39198",
    ISBN = "979-8-89176-390-6"
}
```

## Acknowledgement

Our training and inference codes were built based on [BinaryAlign](https://github.com/ubisoft/ubisoft-laforge-binaryalign).

## License

CC BY-NC-ND 4.0

