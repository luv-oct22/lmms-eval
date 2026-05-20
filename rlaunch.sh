rlaunch --gpu=8 --memory=1600000 --cpu=80 \
--charged-group=pceval_gpu --private-machine=yes \
--mount=gpfs://gpfs1/chenliang1:/mnt/shared-storage-user/chenliang1 \
--mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
--image=registry.h.pjlab.org.cn/ailab-pceval-pceval_gpu/chenliang1:chenliang1-20260413105219 \
-- bash

rjob delete rjob-demo 
rjob submit --name=rjob-demo --gpu 4 --memory 1600000 --cpu 80 \
--enable-sshd \
--charged-group=pceval_gpu --private-machine=group \
--mount=gpfs://gpfs1/chenliang1:/mnt/shared-storage-user/chenliang1 \
--mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
-P 1 \
-e DISTRIBUTED_JOB=true \
--host-network=true \
--image=registry.h.pjlab.org.cn/ailab-pceval-pceval_gpu/chenliang1:chenliang1-20260413105219 \
-- bash -exc /mnt/shared-storage-user/chenliang1/lmms-eval/run.sh


export HF_HUB_OFFLINE=1                                                                                                                                                                                      
export HF_HUB_CACHE=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub


accelerate launch --num_processes 4 -m lmms_eval \
  --model qwen_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct,interleave_visuals=True \
  --tasks visual_simple \
  --batch_size 1 \
  --limit 4 \
  --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub \
  --log_samples

# torchrun --nproc_per_node=4 --standalone \
#     -m lmms_eval \
#     --model qwen3_vl \
#     --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
#     --tasks visual_cot \
#     --batch_size 8 \
#     --limit 360 \
#     --log_samples \
#     --output_path ./logs/visual_cot_test \
#     --verbosity DEBUG \
#     --predict_only

# python -m lmms_eval --model llava_hf --model_args pretrained=llava-hf/llava-1.5-7b-hf,device_map=cuda:0,trust_remote_code=True --tasks visual_cot --batch_size 1 --limit 16 --output_path /mnt/shared-storage-user/chenliang1/huggingface/hub --log_samples 