#!/bin/bash
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:1
#SBATCH --job-name=testgen_3_shot
#SBATCH --output=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/testgen_3_shot_%j.log
#SBATCH --error=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/testgen_3_shot_%j.err

export HF_HOME=/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/hf_cache
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/miniconda3/envs/eg-cfg-env/bin/python -u \
  /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/eg_cfg/test_generation/test_generator_3_shot.py \
  --model-name deepseek-ai/deepseek-coder-1.3b-instruct \
  --n-tests 3 --max-retries 5 \
  --start-idx 0 --end-idx 500 \
  --output /vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman/generated_tests_3_shot.json