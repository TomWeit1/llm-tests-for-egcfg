# LLM-Generated Tests for EG-CFG

This repository contains the code and data for the paper:

**"LLM-Generated Tests for Execution-Guided Code Generation"**  
Omer Seri, Amit Madhala, Tom Weitman, Ido Pony  
NLP Course Project, Tel Aviv University, 2025

## Overview

We investigate whether the human-written assert-based test cases required by [EG-CFG](https://arxiv.org/abs/2506.10948) (Lavon et al., 2025) can be replaced with LLM-generated tests without degrading accuracy. We generate test datasets for MBPP using `deepseek-coder-1.3b` and Claude, and evaluate each as a drop-in replacement for the original tests in the EG-CFG pipeline.

## Repository Structure

```
.
├── data/                                         # Generated test datasets
│   ├── original_tests.json                       # Original MBPP assert-based tests
│   ├── generated_tests_claude.json               # Claude-generated tests
│   ├── generated_tests_deepseek_3_shot.json      # DeepSeek: exactly 3 tests/problem
│   └── generated_tests_deepseek_multi_shot.json  # DeepSeek: variable tests/problem
│
├── test_generation/                              # Scripts for generating test datasets
│   ├── test_generator_3_shot.py                  # Generates exactly 3 tests per problem
│   ├── test_generator_multi_shot.py              # Generates variable number of tests
│   ├── run_test_gen_3_shot.sh                    # Slurm job for 3-shot generator
│   └── run_test_gen_multi_shot.sh                # Slurm job for multi-shot generator
│
├── eg_cfg_changes/                               # Modified EG-CFG source files
│   ├── args_utils.py                             # Added --generated-tests argument
│   └── eg_cfg_session_manager.py                 # Added generated tests loading and substitution
│
├── slurm_egcfg_jobs/                             # Slurm job scripts for EG-CFG runs
│   ├── run_egcfg_original.sh                     # Original tests run
│   ├── run_egcfg_claude.sh                       # Claude tests run
│   ├── run_egcfg_3_shot.sh                       # DeepSeek 3-shot tests run
│   └── run_egcfg_multi_shot.sh                   # DeepSeek multi-shot tests run
│
└── evaluation/
    └── final_eval.py                             # Computes clean accuracy and OOM stats
```

## EG-CFG Changes

Two files from the original [EG-CFG codebase](https://github.com/origo-lav/eg-cfg) were modified:

- **`args_utils.py`** — added `--generated-tests` command-line argument
- **`eg_cfg_session_manager.py`** — added loading of generated tests JSON and substitution of original tests at runtime