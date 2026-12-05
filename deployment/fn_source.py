"""Notebook entry source for the Flash-Next test and submission notebooks."""

SOURCE = r"""
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import time
import zipfile

started = time.monotonic()
started_unix = time.time()
flag = os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower()
if flag not in {'', '0', 'false', '1', 'true'}:
    raise ValueError('unexpected competition rerun flag')
mode = 'COMPETITION' if flag in {'1', 'true'} else '@MODE@'
if mode not in {'SAVE', 'TEST', 'DRY', 'COMPETITION'}:
    raise ValueError('unexpected notebook mode')
seconds = {'SAVE': 300, 'TEST': @TEST_SECONDS@, 'DRY': 2400,
           'COMPETITION': 42600}[mode]
ladder = {'SAVE': '', 'DRY': '', 'TEST': '@TEST_LADDER@',
          'COMPETITION': '@COMPETITION_LADDER@'}[mode]
work = pathlib.Path('/kaggle/working')
inputs = pathlib.Path('/kaggle/input')
first = {'event': 'first_cell', 'unix': started_unix, 'mode': mode,
         'internal_seconds': seconds, 'utilization_ladder': ladder}
(work/'FIRST_CELL.json').write_text(json.dumps(first))
print(json.dumps(first), flush=True)
code = pathlib.Path('/tmp/arc2-fn-code')
code.mkdir()
with zipfile.ZipFile(io.BytesIO(base64.b64decode('@PAYLOAD@'))) as bundle:
    bundle.extractall(code)
name = 'arc-prize-2026-arc-agi-2'
roots = [r for r in (inputs/name, inputs/'competitions'/name) if r.is_dir()]
if len(roots) != 1:
    raise ValueError('expected one competition attachment')
solutions = None
if mode in {'TEST', 'DRY'}:
    challenge = roots[0]/'arc-agi_evaluation_challenges.json'
    if (roots[0]/'arc-agi_evaluation_solutions.json').is_file():
        solutions = roots[0]/'arc-agi_evaluation_solutions.json'
else:
    challenge = roots[0]/'arc-agi_test_challenges.json'
tasks = json.loads(challenge.read_text())
if any('output' in row for task in tasks.values() for row in task['test']):
    raise ValueError('test truth cannot enter inference')
outputs = sum(len(t['test']) for t in tasks.values())
output = {tid: [{'attempt_1': row['input'], 'attempt_2': row['input']}
                for row in task['test']] for tid, task in tasks.items()}
tmp = work/'submission.json.tmp'
tmp.write_text(json.dumps(output))
os.replace(tmp, work/'submission.json')
(work/'INPUT_RECEIPT.json').write_text(json.dumps({
    'mode': mode, 'tasks': len(tasks), 'outputs': outputs,
    'challenge': str(challenge),
    'challenge_bytes': challenge.stat().st_size,
    'scored_with': str(solutions) if solutions else None}))
print(json.dumps({'event': 'fallback_saved', 'tasks': len(tasks),
                  'outputs': outputs, 'mode': mode}), flush=True)
if mode != 'SAVE':
    wheels = list(inputs.rglob('mini_swe_agent-2.3.0-py3-none-any.whl'))
    if not wheels:
        raise RuntimeError('offline Mini wheelhouse missing')
    deps = pathlib.Path('/tmp/arc2-fn-mini-deps')
    directories = sorted({p.parent for p in inputs.rglob('*.whl')
                          if 'vllm' not in str(p.parent).lower()})
    links = [a for path in directories for a in ('--find-links', str(path))]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
        '--no-compile', '--target', str(deps), *links,
        'mini-swe-agent==2.3.0', 'numpy==2.5.4', 'scipy==1.18.0',
        'httpx==0.28.1', 'openai==2.14.0', 'pydantic==2.12.5'],
        check=True, timeout=min(300, started + seconds - time.monotonic()))
    sys.path.insert(0, str(code))
    from arcagi2 import lifecycle
    env = dict(os.environ)
    env.update(PYTHONPATH=str(code)+':'+str(deps),
        ARC2_RUN_MODE='TEST' if mode == 'DRY' else mode,
        FN_DRY_RUN='1' if mode == 'DRY' else '',
        ARC2_CHALLENGE=str(challenge),
        FN_SOLUTIONS=str(solutions) if solutions else '',
        FN_UTIL_LADDER=ladder,
        ARC2_NOTEBOOK_DEADLINE=str(started+seconds),
        FN_NOTEBOOK_STARTED=str(started),
        MSWEA_SILENT_STARTUP='1',
        MSWEA_GLOBAL_CONFIG_DIR='/tmp/arc2-fn-mini-config',
        MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT='1')
    lifecycle.supervise([sys.executable, '-u', '-m', 'deployment.fn_notebook',
        '--root', str(work/'arc2-fn-run')], cwd=code, env=env,
        root=work/'arc2-fn-lifecycle',
        timeout=started+seconds-time.monotonic(), maximum_timeout=seconds,
        deadline=started+seconds, grace_seconds=5)
"""
