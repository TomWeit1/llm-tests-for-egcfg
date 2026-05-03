"""
Test Generator for EG-CFG
Generates unit tests from problem descriptions to replace ground-truth tests.
"""

import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from collections import OrderedDict


TEST_GEN_PROMPT = """\
You are an expert Python programmer. Given a problem description and function name, generate assert-based unit test cases.

Problem: {problem_text}
Function name: {function_name}

Requirements:
- Each test must be a single assert statement
- Format: assert {function_name}(inputs) == expected_output
- Prefer diverse inputs that test different behaviors of the function
- Do NOT include any explanation, only the assert statements

Tests:
"""


def extract_function_name(test_list):
    for test in test_list:
        match = re.search(r'assert\s+(\w+)\s*\(', test)
        if match:
            return match.group(1)
    return None


def parse_generated_tests(generated_text, function_name):
    lines = generated_text.strip().split('\n')
    valid_tests = []
    for line in lines:
        line = line.strip()
        if not line.startswith('assert'):
            continue
        if function_name not in line:
            continue
        if '==' not in line:
            continue
        try:
            compile(line, '<string>', 'exec')
            valid_tests.append(line)
        except SyntaxError:
            continue
    return valid_tests


def generate_tests_for_problem(problem, model, tokenizer, device):
    function_name = extract_function_name(problem['test_list'])
    if not function_name:
        function_name = problem.get('entry_point', 'solution')

    prompt = TEST_GEN_PROMPT.format(
        problem_text=problem['text'].strip(),
        function_name=function_name,
    )

    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    input_len = inputs['input_ids'].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    tests = parse_generated_tests(generated_text, function_name)
    return tests, function_name, generated_text


def load_mbpp_problems():
    test_ds = load_dataset('google-research-datasets/mbpp', 'full', split='test')
    problems = OrderedDict((example['task_id'], example) for example in test_ds)
    return problems


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-name', default='deepseek-ai/deepseek-coder-1.3b-instruct')
    parser.add_argument('--start-idx', type=int, default=0)
    parser.add_argument('--end-idx', type=int, default=500)
    parser.add_argument('--output', default='generated_tests_multi_shot.json')
    args = parser.parse_args()

    print(f"Loading model: {args.model_name}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    print("Loading MBPP problems...")
    problems = load_mbpp_problems()
    problem_list = list(problems.items())
    problem_list = problem_list[args.start_idx:args.end_idx]

    results = {}

    for task_id, problem in problem_list:
        print(f"Task {task_id}: {problem['text'][:60]}...")
        generated_tests, function_name, raw_output = generate_tests_for_problem(
            problem, model, tokenizer, device
        )
        print(f"Generated: {generated_tests}")
        results[str(task_id)] = {
            'task_id': task_id,
            'function_name': function_name,
            'problem_text': problem['text'],
            'ground_truth_tests': problem['test_list'],
            'generated_tests': generated_tests,
            'raw_output': raw_output,
            'n_generated': len(generated_tests),
        }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to {args.output}")
    total = len(results)
    avg = sum(r['n_generated'] for r in results.values()) / total if total else 0
    print(f"Total: {total}, Avg tests/problem: {avg:.1f}")


if __name__ == '__main__':
    main()