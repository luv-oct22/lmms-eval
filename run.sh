cd /mnt/shared-storage-user/chenliang1/lmms-eval
conda deactivate
source .venv/bin/activate
export TRANSFORMERS_CACHE=""
export HF_HUB_CACHE=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub
export HF_HOME=/mnt/shared-storage-user/chenliang1/hf_cache
export HF_HUB_OFFLINE=1

accelerate launch --num_processes 1 -m lmms_eval \
  --model internvl3_5 \
  --model_args  pretrained=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--OpenGVLab--InternVL3_5-241B-A28B/snapshots/8e5cfda1dabab9bdc76a3931bf77ecae150a33c8,device_map=auto \
  --tasks visual_cot \
  --batch_size 1 \
  --limit 400 \
  --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub \
  --log_samples

--dist-url "tcp://${MASTER_ADDR}:6000" \
--dist-backend 'nccl' \
--multiprocessing-distributed \
--world-size ${NODE_COUNT} \
--rank ${NODE_RANK} \
--dummy

# python -m lmms_eval --model internvl2 --model_args pretrained=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--OpenGVLab--InternVL2-26B,device_map=auto,num_layers=48 --tasks visual_cot --batch_size 1 --limit 3 --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub --log_samples

# CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 -m lmms_eval \
#   --model internvl3_5 \
#   --model_args  /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--lmms-lab--LLaVA-OneVision-1.5-8B-Instruct/snapshots/2e2c9d46dee2f1fb75ccc00464a37bc81ae894ed \
#   --tasks visual_cot \
#   --batch_size 1 \
#   --limit 400 \
#   --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub \
#   --log_samples

# python -m lmms_eval --model llava_onevision1_5 --model_args pretrained=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--lmms-lab--LLaVA-OneVision-1.5-8B-Instruct/snapshots/2e2c9d46dee2f1fb75ccc00464a37bc81ae894ed --tasks visual_cot --batch_size 1 --limit 1 --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub --log_samples 2>&1 | tail -30  