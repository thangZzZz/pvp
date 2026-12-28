DATA_PATH=data/synthetic
MODEL_PATH=microsoft/mdeberta-v3-base
IS_PRETRAINED=true
REVERSE_RATIO=0.5
NEGATIVE_RATIO=0.2
EXPERIMENT_NAME=pvp_sphere_bi${REVERSE_RATIO}_neg${NEGATIVE_RATIO}
PROJECT_DIR=outputs
SAVE_PATH=$PROJECT_DIR/models
LOG_DIR=$PROJECT_DIR/logs


python -m src.train_span \
    --train_path $DATA_PATH/train.json \
    --eval_path $DATA_PATH/dev.json \
    --model_path $MODEL_PATH \
    --save_path $SAVE_PATH \
    --log_dir $LOG_DIR \
    --name $EXPERIMENT_NAME \
    --num_train_epochs 5 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --bs 64 \
    --warmup_ratio 0. \
    --logging_steps 50 \
    --save_steps 500 \
    --max_steps 1000000 \
    --threshold .5 \
    --reverse_flip_ratio $REVERSE_RATIO \
    --negative_flip_ratio $NEGATIVE_RATIO \
    --do_train \
    --do_eval \
    --sphere_dro \
    --sphere_ratio .5 \
    --save_strategy steps \
    --is_pretrained $IS_PRETRAINED