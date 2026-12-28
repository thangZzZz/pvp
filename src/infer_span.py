import torch
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from dataclasses import dataclass, field  
from typing import Optional  

from torch.utils.data import DataLoader  

from src.dataset import SpanTokenDataset  
from src.infer_utils import evaluation_span_bidirectional_batched, load_files  
from src.models import AutoModelForBinaryTokenClassification  


@dataclass
class ScriptArguments:
    # dataset args
    train_path: str = field(
        default=None, metadata={"help": "Path to the training dataset file."}
    )
    eval_path: str = field(
        default=None, metadata={"help": "Path to the evaluation dataset file."}
    )

    do_train: Optional[bool] = field(
        default=False, metadata={"help": "Set to True to perform training."}
    )
    do_eval: Optional[bool] = field(
        default=False, metadata={"help": "Set to True to perform evaluation."}
    )

    # model args
    model_path: Optional[str] = field(
        default="microsoft/mdeberta-v3-base",
        metadata={
            "help": "Path to the model (either from Hugging Face or a local path)."
        },
    )
    is_pretrained: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Indicate whether the model has been fine-tuned on word alignment data before."
        },
    )
    dropout_rate: Optional[float] = field(
        default=0.1, metadata={"help": "Dropout rate for the model."}
    )
    threshold: Optional[float] = field(
        default=0.5, metadata={"help": "Threshold for binary classification."}
    )
    max_steps: Optional[int] = field(
        default=100000, metadata={"help": "Threshold for binary classification."}
    )
    # training args
    num_train_epochs: Optional[int] = field(
        default=5, metadata={"help": "Number of training epochs."}
    )
    learning_rate: Optional[float] = field(
        default=2e-5, metadata={"help": "Learning rate for the optimizer."}
    )
    weight_decay: Optional[float] = field(
        default=1e-2, metadata={"help": "Weight decay for the optimizer."}
    )
    bs: Optional[int] = field(default=8, metadata={"help": "Batch size for training."})
    warmup_ratio: Optional[float] = field(
        default=0.1, metadata={"help": "Warmup ratio for learning rate scheduling."}
    )
    logging_steps: Optional[int] = field(
        default=100, metadata={"help": "Number of steps between logging events."}
    )
    save_strategy: Optional[str] = field(
        default="steps",
        metadata={"help": "Strategy for saving checkpoints. Options: 'epoch', 'end'."},
    )
    save_steps: Optional[int] = field(default=500)
    gradient_checkpointing: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Enable gradient checkpointing to save memory if set to True."
        },
    )
    mixed_precision: Optional[str] = field(
        default="bf16",
        metadata={"help": "Mixed precision training mode. Options: 'fp16', 'bf16'."},
    )
    save_path: str = field(
        default=None, metadata={"help": "Directory to save the model checkpoints."}
    )
    log_dir: str = field(
        default=None, metadata={"help": "Directory to save training logs."}
    )
    output_path: str = field(
        default=None, metadata={"help": "Directory to save training logs."}
    )
    name: str = field(
        default=None, metadata={"help": "Name of the run, used for saving and logging."}
    )
    log_with: str = field(
        default="tensorboard",
        metadata={"help": "Logging tool to use. Options: 'tensorboard', 'wandb'."},
    )


def quick_dir(file):
    import os
    import os.path as osp

    os.makedirs(osp.dirname(file), exist_ok=True)


def writef(content, path):
    # Override existing contents
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main(args: ScriptArguments):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading the model", args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    config = AutoConfig.from_pretrained(args.model_path)
    config.classifier_dropout = args.dropout_rate
    model = AutoModelForBinaryTokenClassification.from_pretrained(
        args.model_path, config=config
    )
 
    context_sep = " [SPAN_SEP] "
    if not args.is_pretrained:
        print("Adding a special token")
        special_tokens_dict = {"additional_special_tokens": [context_sep]}
        tokenizer.add_special_tokens(special_tokens_dict)
        model.resize_token_embeddings(len(tokenizer))

    print("Loading the dataset")
    print(args.eval_path)
    bundles = load_files(args.eval_path, infer_mode=True)
    if len(bundles) == 4: 
        bundles = bundles[:-1]
    eval_lines_src, eval_lines_tgt, eval_gold_lines = bundles

    print(device)
    model.to(device)


    eval_dataset = SpanTokenDataset(
        tokenizer,
        eval_lines_src,
        eval_lines_tgt,
        eval_gold_lines,
        do_inference=True,
        context_sep=context_sep,
    )

    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.bs * 2,
        shuffle=False,
        num_workers=4,
        collate_fn=eval_dataset.collate_fn_span,
    )

    results = evaluation_span_bidirectional_batched(
        dataloader=eval_dataloader,
        model=model,
        threshold=args.threshold,
        infer_mode=True,
        device=device,
    )

    quick_dir(args.output_path)
    writef(results, args.output_path)
    print(f"Wrote to {args.output_path}")


if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    main(args)
