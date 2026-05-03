#!/bin/bash
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:1
#SBATCH --job-name=testgen_multi_shot
#SBATCH --output=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/testgen_multi_shot_%j.log
#SBATCH --error=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/testgen_multi_shot_%j.err

export HF_HOME=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/hf_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/miniconda3/envs/eg-cfg-env/bin/python -u \
  /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/eg_cfg/test_generation/test_generator_multi_shot.py \
  --model-name deepseek-ai/deepseek-coder-1.3b-instruct \
  --start-idx 0 --end-idx 500 \
  --output /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/generated_tests_multi_shot.json