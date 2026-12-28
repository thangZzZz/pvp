method_name=pvp
data_name=exp
ckpt_file=XIE2021/pvp_checkpoint # replace with your local path
language_file=massive/eng_afr_test.json # replace with target language file
data_file=data/${data_name}/${language_file}
intermediate_output_file=outputs/infer/intermediate/${data_name}/${method_name}/${language_file}
final_output_file=outputs/infer/final/${data_name}/${method_name}/${language_file}

python -m src.infer_span \
    --eval_path ${data_file} \
    --model_path ${ckpt_file} \
    --output_path ${intermediate_output_file} \
    --threshold .5 \
    --do_eval \
    --is_pretrained

python -m src.match_span \
    --convert_path ${data_file} \
    --align_path ${intermediate_output_file} \
    --out_path ${final_output_file} \
    --match_mode aggregated

python -m src.build_explicit_score --override True