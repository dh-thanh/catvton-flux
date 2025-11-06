export MODEL_NAME="/SSD1/workspace/Tryonic-AI/huggingface_models/FLUX.1-dev"
export INSTANCE_DIR="dog"
export OUTPUT_DIR="trained-flux-inpaint-rec-dc-lower-no-ignore-upper"
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0

accelerate launch --config_file accelerate_config.yaml train_flux_inpaint.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --pretrained_inpaint_model_name_or_path="/SSD1/workspace/Tryonic-AI/huggingface_models/flux1-fill-dev-diffusers" \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --mixed_precision="bf16" \
  --train_batch_size=1 \
  --guidance_scale=1 \
  --gradient_accumulation_steps=8 \
  --optimizer="adamw" \
  --use_8bit_adam \
  --learning_rate=2e-5 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=100000 \
  --validation_epochs=2500 \
  --validation_steps=1000 \
  --seed="42" \
  --dataroot="/SSD1/workspace/Tryonic-AI/datasets/dresscode" \
  --train_data_list="VITONHD_train_paired.txt"  \
  --train_verification_list="validation_paired_50.txt"  \
  --validation_data_list="test_paired_50.txt"  \
  --height=768 \
  --width=576 \
  --max_sequence_length=512  \
  --checkpointing_steps=1000  \
  --report_to="wandb" \
  --train_base_model \
  --dataset="dresscode" \
  # --resume_from_checkpoint="latest"  \