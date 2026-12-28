import torch
from transformers import (
    AdamW,
    AutoConfig,
    AutoTokenizer,
    HfArgumentParser,
    get_linear_schedule_with_warmup,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import os  
from dataclasses import dataclass, field  
from typing import Optional  

from accelerate import Accelerator  
from torch.utils.data import DataLoader  
from tqdm import tqdm  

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

    group_dro: Optional[bool] = field(default=False)
    sphere_dro: Optional[bool] = field(default=False)
    sphere_ratio: Optional[float] = field(default=-1.0)
    reverse_flip_ratio: Optional[float] = field(default=-1.0)
    negative_flip_ratio: Optional[float] = field(default=-1.0)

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
        default=1000000, metadata={"help": "Threshold for binary classification."}
    )
    true_max_steps: Optional[int] = field(
        default=80000, metadata={"help": "Threshold for binary classification."}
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
    seed: int = field(default=42, metadata={"help": "Seed"})
    name: str = field(
        default=None, metadata={"help": "Name of the run, used for saving and logging."}
    )
    log_with: str = field(
        default="tensorboard",
        metadata={"help": "Logging tool to use. Options: 'tensorboard', 'wandb'."},
    )


def main(args: ScriptArguments):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.do_train and not args.do_eval:
        raise ValueError("You should set at least 'do_eval' or 'do_train' as True.")

    # keep track of experiments with tensorboard logs

    if args.do_train:
        base_path = os.path.join(args.save_path, args.name)
        save_path = base_path
        i = 0
        while os.path.exists(save_path):
            save_path = f"{base_path}_v{i}"
            i += 1
        args.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        log_dir = os.path.join(args.log_dir, args.name)

        accelerator = Accelerator(
            mixed_precision=args.mixed_precision,
            log_with=args.log_with,
            project_dir=log_dir,
        )
        accelerator.init_trackers(".")
        accelerator.print(args)
        device = accelerator.device
        from accelerate.utils import set_seed

        set_seed(args.seed, device_specific=True)

    print("Loading the model")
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
    if args.do_train:
        lines_src, lines_tgt, gold_lines, lines_lans = load_files(args.train_path)
    eval_lines_src, eval_lines_tgt, eval_gold_lines, eval_lines_lans = load_files(
        args.eval_path
    )

    set_lan_ids = set()
    for pair in lines_lans + eval_lines_lans:
        set_lan_ids.add(pair[0])
        set_lan_ids.add(pair[1])
    set_lan_ids.remove("eng_Latn")  # single
    list_lan_ids = sorted(list(set_lan_ids))

    if args.do_train:
        train_dataset = SpanTokenDataset(
            tokenizer,
            lines_src,
            lines_tgt,
            gold_lines,
            context_sep=context_sep,
            args=args,
            lines_lans=lines_lans,
            list_lan_ids=list_lan_ids,
        )

        train_dataloader = DataLoader(
            train_dataset,
            shuffle=True,
            collate_fn=train_dataset.collate_fn_span,
            batch_size=args.bs,
            num_workers=4,
        )

        # number_of_steps = len(train_dataloader) * args.num_train_epochs
        warmup_steps = args.warmup_ratio * args.max_steps

        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if (not (any(nd in n for nd in no_decay)))
                ],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if (any(nd in n for nd in no_decay))
                ],
                "weight_decay": 0.0,
            },
        ]

        if args.group_dro:
            from src.models import GroupWeight

            group_scales = GroupWeight(len(train_dataset.list_lan_ids))
            optimizer_grouped_parameters[0]["params"] = optimizer_grouped_parameters[0][
                "params"
            ] + list(group_scales.parameters())
            group_scales = accelerator.prepare(group_scales)
            group_scales.train()

        if args.sphere_dro:
            num_actual_samples = int(args.sphere_ratio * args.bs)

        optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.max_steps
        )

        model, optimizer, scheduler, train_dataloader = accelerator.prepare(
            model, optimizer, scheduler, train_dataloader
        )


    if args.do_eval:
        eval_dataset = SpanTokenDataset(
            tokenizer,
            eval_lines_src,
            eval_lines_tgt,
            eval_gold_lines,
            do_inference=True,
            context_sep=context_sep,
            args=args,
            lines_lans=eval_lines_lans,
            list_lan_ids=list_lan_ids,
        )

        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=args.bs * 2,
            shuffle=False,
            num_workers=4,
            collate_fn=eval_dataset.collate_fn_span,
        )

    if args.do_train:
        accelerator.wait_for_everyone()
        accelerator.print("*** Start Training ***")
        accelerator.print(" Num examples = ", len(train_dataset))
        accelerator.print(" Batch Size per device = ", args.bs)
        accelerator.print(" Total optimization steps = ", args.true_max_steps)
        pbar = tqdm(
            args.true_max_steps,
            total=args.true_max_steps,
            disable=not accelerator.is_local_main_process,
        )
        global_step, globalstep_last_logged = 0, 0
        total_loss_scalar = 0.0
        best_acc = -1

        set_checkpoint = set()

        while global_step <= args.true_max_steps:
            for batch in train_dataloader:
                model.train()

                batch = {k: v.to(model.device) for k, v in batch.items()}

                if args.group_dro:
                    loss = model.group_forward(
                        model.deberta, group_scales, **batch
                    ).loss
                elif args.sphere_dro:
                    loss = model.sphere_forward(
                        model.deberta, num_actual_samples=num_actual_samples, **batch
                    ).loss
                else:
                    loss = model(**batch).loss

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
                if not accelerator.optimizer_step_was_skipped:
                    scheduler.step()

                global_step += 1
                total_loss_scalar += round(loss.item(), 4)

                if global_step % args.logging_steps == 0:
                    tr_loss = round(
                        total_loss_scalar / (global_step - globalstep_last_logged), 4
                    )
                    globalstep_last_logged = global_step
                    total_loss_scalar = 0.0
                    accelerator.log({"loss": tr_loss}, step=global_step)
                    # accelerator.print(tr_loss)

                pbar.update(1)

                if (
                    args.do_eval
                    and args.save_strategy == "steps"
                    and global_step != 0
                    and global_step % args.save_steps == 0
                ):
                    accelerator.wait_for_everyone()
                    if accelerator.is_local_main_process:
                        accuracy = evaluation_span_bidirectional_batched(
                            dataloader=eval_dataloader,
                            model=model,
                            threshold=args.threshold,
                            infer_mode=False,
                            device=device,
                        )
                        accelerator.log({"accuracy": accuracy}, step=global_step)

                        accelerator.print(
                            "*** Step {}... Accuracy {} ***".format(
                                global_step, accuracy
                            )
                        )
                        if accuracy > best_acc:
                            for k in set_checkpoint:
                                import os.path as osp
                                import shutil as sht

                                if osp.exists(k):
                                    sht.rmtree(k)
                                    accelerator.print("Removed {}".format(k))
                            unwrapped_model = accelerator.unwrap_model(model)
                            accelerator.print("Found a better model. Saving the model")
                            save_epoch_path = os.path.join(
                                args.save_path,
                                f"checkpoint_step{global_step}_{accuracy}",
                            )
                            unwrapped_model.save_pretrained(save_epoch_path)
                            tokenizer.save_pretrained(save_epoch_path)
                            best_acc = accuracy
                            set_checkpoint.add(save_epoch_path)

                if global_step > args.true_max_steps:
                    break

        accelerator.print("*** End of Training ***")
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)


if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    main(args)
