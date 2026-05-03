import json, os

def get_sets(results_dir):
    attempted = set()
    solved = set()
    solved_g0 = set()
    oom = set()
    if not os.path.exists(results_dir):
        print(f"NOT FOUND: {results_dir}")
        return attempted, solved, solved_g0, oom
    for fname in os.listdir(results_dir):
        if not fname.endswith('.json'):
            continue
        task_id = fname.split('_gamma')[0].split('task_id=')[1]
        attempted.add(task_id)
        try:
            with open(os.path.join(results_dir, fname)) as f:
                data = json.load(f)
            if 'OutOfMemory' in str(data) or 'out of memory' in str(data):
                oom.add(task_id)
            if data.get('passed', False):
                solved.add(task_id)
                if 'gamma=0.0' in fname:
                    solved_g0.add(task_id)
        except:
            pass
    return attempted, solved, solved_g0, oom

base = '/vol/joberant_nobck/data/NLP_368307701_2526a/tomweitman'
path = 'mbpp/deepseek-ai_deepseek-coder-1.3b-instruct/ns2t0.7d3k1_ln'

og_att,  og_sol,  og_g0,  og_oom  = get_sets(f'{base}/results_egcfg_original/{path}')
ms_att,  ms_sol,  ms_g0,  ms_oom  = get_sets(f'{base}/results_egcfg_multi_shot/{path}')
s3_att,  s3_sol,  s3_g0,  s3_oom  = get_sets(f'{base}/results_egcfg_3_shot/{path}')
cl_att,  cl_sol,  cl_g0,  cl_oom  = get_sets(f'{base}/results_egcfg_claude/{path}')

def print_clean(label, att, sol, g0, oom):
    clean = att - oom
    zs = len(g0 & clean)
    eg = len(sol & clean)
    n = len(clean)
    print(f"{label}: zero-shot={zs}/{n} ({zs/max(n,1)*100:.1f}%)  EG-CFG={eg}/{n} ({eg/max(n,1)*100:.1f}%)  OOM={len(oom)}/{len(att)}")

print("=== Clean accuracy (per condition) ===")
print_clean("Original Dataset     ", og_att, og_sol, og_g0, og_oom)
print_clean("DeepSeek (multi-shot)", ms_att, ms_sol, ms_g0, ms_oom)
print_clean("DeepSeek (3 shot)    ", s3_att, s3_sol, s3_g0, s3_oom)
print_clean("Claude               ", cl_att, cl_sol, cl_g0, cl_oom)

all_clean = (og_att - og_oom) & (ms_att - ms_oom) & (s3_att - s3_oom) & (cl_att - cl_oom)
print(f"\n=== Problems clean in all datasets: {len(all_clean)} ===")
for label, sol, g0 in [
    ("Original Dataset     ", og_sol, og_g0),
    ("DeepSeek (multi-shot)", ms_sol, ms_g0),
    ("DeepSeek (3 shot)    ", s3_sol, s3_g0),
    ("Claude               ", cl_sol, cl_g0),
]:
    zs = len(g0 & all_clean)
    eg = len(sol & all_clean)
    n = len(all_clean)
    print(f"{label}: zero-shot={zs}/{n} ({zs/max(n,1)*100:.1f}%)  EG-CFG={eg}/{n} ({eg/max(n,1)*100:.1f}%)")