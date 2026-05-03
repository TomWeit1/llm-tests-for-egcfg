import re
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from collections import OrderedDict

TEST_GEN_PROMPT = """\
You are an expert Python programmer. Given a problem description and function name, generate exactly {n_tests} assert-based unit test cases.

Problem: {problem_text}
Function name: {function_name}

Requirements:
- Generate exactly {n_tests} assert statements, no more, no less
- Format: assert {function_name}(inputs) == expected_output
- Choose the {n_tests} most informative tests: cover typical inputs, edge cases, and boundary conditions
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
    seen = set()
    for line in lines:
        line = line.strip()
        if not line.startswith('assert'):
            continue
        if function_name not in line:
            continue
        if '==' not in line:
            continue
        if line in seen:
            continue
        try:
            compile(line, '<string>', 'exec')
            valid_tests.append(line)
            seen.add(line)
        except SyntaxError:
            continue
    return valid_tests

def generate_tests_for_problem(problem, model, tokenizer, device, n_tests=3, max_retries=5):
    function_name = extract_function_name(problem['test_list'])
    if not function_name:
        function_name = problem.get('entry_point', 'solution')

    prompt = TEST_GEN_PROMPT.format(
        n_tests=n_tests,
        problem_text=problem['text'].strip(),
        function_name=function_name,
    )

    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    input_len = inputs['input_ids'].shape[1]

    collected = []
    seen = set()

    for attempt in range(max_retries):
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
        new_tests = parse_generated_tests(generated_text, function_name)
        for t in new_tests:
            if t not in seen:
                collected.append(t)
                seen.add(t)
        if len(collected) >= n_tests:
            break
        print(f"    Retry {attempt + 1}/{max_retries}: {len(collected)}/{n_tests} tests so far", flush=True)

    if len(collected) >= n_tests:
        return collected[:n_tests], function_name
    else:
        return [], function_name

def load_mbpp_problems():
    test_ds = load_dataset('google-research-datasets/mbpp', 'full', split='test')
    problems = OrderedDict((example['task_id'], example) for example in test_ds)
    return problems

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-name', default='deepseek-ai/deepseek-coder-1.3b-instruct')
    parser.add_argument('--n-tests', type=int, default=3)
    parser.add_argument('--max-retries', type=int, default=5)
    parser.add_argument('--start-idx', type=int, default=0)
    parser.add_argument('--end-idx', type=int, default=500)
    parser.add_argument('--output', default='generated_tests_3_shot.json')
    args = parser.parse_args()

    results = {}
    if os.path.exists(args.output):
        with open(args.output) as f:
            results = json.load(f)
        print(f"Resuming - {len(results)} problems already done", flush=True)

    print(f"Loading model: {args.model_name}", flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    print("Loading MBPP problems...", flush=True)
    problems = load_mbpp_problems()
    problem_list = list(problems.items())[args.start_idx:args.end_idx]

    for i, (task_id, problem) in enumerate(problem_list):
        str_id = str(task_id)
        if str_id in results:
            continue

        print(f"[{i+1}/{len(problem_list)}] Task {task_id}: {problem['text'][:60]}...", flush=True)

        tests, function_name = generate_tests_for_problem(
            problem, model, tokenizer, device,
            n_tests=args.n_tests,
            max_retries=args.max_retries,
        )

        if tests:
            print(f"  -> {len(tests)} tests generated", flush=True)
        else:
            print(f"  -> failed after {args.max_retries} retries, skipping", flush=True)

        results[str_id] = {
            'task_id': task_id,
            'function_name': function_name,
            'problem_text': problem['text'],
            'ground_truth_tests': problem['test_list'],
            'generated_tests': tests,
        }

        if (i + 1) % 10 == 0:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    total = len(results)
    with_tests = sum(1 for r in results.values() if r['generated_tests'])
    print(f"\nDone. {with_tests}/{total} problems got exactly 3 tests. {total - with_tests} skipped.", flush=True)

if __name__ == '__main__':
    main()