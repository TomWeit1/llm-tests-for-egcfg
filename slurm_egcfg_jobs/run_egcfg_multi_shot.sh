#!/bin/bash
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:1
#SBATCH --job-name=egcfg_multi_shot
#SBATCH --output=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/egcfg_multi_shot_%j.log
#SBATCH --error=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/egcfg_multi_shot_%j.err

export HF_HOME=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/hf_cache
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

cd /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/eg_cfg
/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/miniconda3/envs/eg-cfg-env/bin/python -u eg_cfg/eg_cfg.py \
  --model-name deepseek-ai/deepseek-coder-1.3b-instruct \
  --deployment-type local \
  --dataset mbpp \
  --prompt-type deepseek_instruct \
  --n \
  --s 2 \
  --t 0.7 \
  --d 3 \
  --start-idx 1 \
  --end-idx 500 \
  --prod \
  --generated-tests /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/generated_tests_multi_shot.json \
  --results-dir /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/results_egcfg_multi_shot