"""CPU checks for step discovery, real process concurrency and aggregate integrity."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import pytest

from evaluation import run_eval, sweep_eval
from evaluation.common import atomic_json, file_lock


def checkpoints(tmp_path, steps=(10, 20, 90)):
    root = tmp_path / 'checkpoints'
    for step in steps:
        actor = root / f'global_step_{step}/actor'
        actor.mkdir(parents=True)
        atomic_json(actor / 'fsdp_config.json', {'world_size': 1})
        (actor / 'model_world_size_1_rank_0.pt').write_bytes(b'weights')
    return root


def fake_evaluate(args, *, merge_lock=None):
    """Runs in actual spawned workers, without CUDA or downloaded models."""
    assert os.environ['CUDA_VISIBLE_DEVICES'] == args.gpus
    assert os.environ['EVALPLUS_CACHE_DIR'] == str(args.out / 'evalplus_cache')
    step = int(args.step)
    mode = Path(args.checkpoint_root) / 'mode'
    mode = mode.read_text() if mode.exists() else ''
    if step == 20 and mode == 'fail':
        raise RuntimeError('intentional step 20 failure')
    if step == 20 and mode == 'crash':
        os._exit(23)
    args.out.mkdir(parents=True, exist_ok=True)
    # Every first-wave worker must be active before any one can finish.
    first_wave = tuple(range(20, 100, 10)) if mode == 'eight-workers' else (10, 20)
    if step in first_wave:
        (args.out.parent / f'ready_{step}').touch()
        deadline = time.monotonic() + 10
        while not all((args.out.parent / f'ready_{s}').exists() for s in first_wave):
            if mode in ('fail', 'crash') or time.monotonic() > deadline:
                break
            time.sleep(0.01)
        if mode in ('', 'eight-workers'):
            assert all((args.out.parent / f'ready_{s}').exists() for s in first_wave), 'Insufficient concurrent steps'
    with file_lock(merge_lock):
        time.sleep(0.02)
    output = args.out / f'eval_n{args.math_n}'
    rows = {suite: {'n_problems': 1, 'n': args.math_n, 'accuracy': step / 100,
                   'pass_at_k': {'base': {'pass@1': 0.5}, 'plus': {'pass@1': 0.25}}}
            for suite in args.suites}
    atomic_json(output / 'summary.json', {
        'status': 'complete', 'config': {'model': {'step': 999 if mode == 'wrong-step' else step}},
        'results': rows})
    return output


@pytest.mark.parametrize('selector,expected', [
    ('all', [10, 20, 90]), ('last:2', [20, 90]),
    ('90,10,10', [10, 90]), ('10:20:10,90', [10, 20, 90]),
])
def test_step_selection(tmp_path, selector, expected):
    root = checkpoints(tmp_path)
    (root / 'global_step_bad').mkdir()
    (root / 'global_step_30').mkdir()
    (root / 'global_step_100').touch()  # A file is not a saved checkpoint directory.
    assert sweep_eval.select_steps(root, selector) == expected


@pytest.mark.parametrize('selector', ['', 'latest', 'last:0', '10:20', '10:20:0', '20:10:1', '-1', '10,30'])
def test_bad_or_missing_steps_fail(tmp_path, selector):
    with pytest.raises((ValueError, FileNotFoundError)):
        sweep_eval.select_steps(checkpoints(tmp_path), selector)


def test_incomplete_actor_weights_are_not_selected(tmp_path):
    root = checkpoints(tmp_path)
    (root / 'global_step_90/actor/model_world_size_1_rank_0.pt').write_bytes(b'')
    assert sweep_eval.select_steps(root, 'all') == [10, 20]
    with pytest.raises(FileNotFoundError, match='incomplete actor weights'):
        sweep_eval.select_steps(root, '90')


def arguments(tmp_path, root, *extra):
    return sweep_eval.parse_args([
        '--checkpoint-root', str(root), '--out', str(tmp_path / 'out'),
        '--gpus', '2,3,6,7', '--gpus-per-step', '2', '--suites', 'aime26,humaneval',
        '--math-tp', '2', '--limit', '1', *extra])


def test_default_eight_workers_each_own_one_gpu(tmp_path):
    root = checkpoints(tmp_path, tuple(range(10, 100, 10)))
    (root / 'mode').write_text('eight-workers')
    args = sweep_eval.parse_args(['--checkpoint-root', str(root), '--out', str(tmp_path / 'out'),
                                 '--gpus', '0,1,2,3,4,5,6,7'])
    assert (args.steps, args.gpus_per_step, args.math_tp, args.code_tp) == ('last:8', 1, 1, 1)
    output = sweep_eval.sweep(args, evaluator=fake_evaluate)
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['status'] == 'complete'
    assert list(summary['steps']) == [str(s) for s in range(20, 100, 10)]
    first = list(summary['steps'].values())
    assert {r['gpus'] for r in first} == set(map(str, range(8)))
    assert len({r['pid'] for r in first}) == 8
    assert max(r['started_at'] for r in first) < min(r['finished_at'] for r in first)


def test_real_workers_overlap_reuse_groups_and_collect_exact_results(tmp_path):
    root = checkpoints(tmp_path)
    output = sweep_eval.sweep(arguments(tmp_path, root), evaluator=fake_evaluate)
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['status'] == 'complete' and summary['smoke_test']
    assert list(summary['steps']) == ['10', '20', '90']
    first, second, third = [summary['steps'][str(s)] for s in (10, 20, 90)]
    assert set(first['gpus'].split(',')).isdisjoint(second['gpus'].split(','))
    assert first['started_at'] < second['finished_at'] and second['started_at'] < first['finished_at']
    assert third['pid'] in (first['pid'], second['pid'])  # A freed worker picked up the third step.
    for step, result in summary['steps'].items():
        assert f'global_step_{step}' in result['summary_file']
        assert result['results']['aime26']['accuracy'] == int(step) / 100
    rows = list(csv.DictReader((output / 'summary.csv').open()))
    assert len(rows) == 6 and {r['step'] for r in rows} == {'10', '20', '90'}
    assert all(r['pass_at_k.plus.pass@1'] == '0.25' for r in rows)
    # A changed sampling protocol must not collect summaries from the previous run.
    changed = sweep_eval.sweep(arguments(tmp_path, root, '--math-n', '2'), evaluator=fake_evaluate)
    assert changed != output
    result = json.loads((changed / 'summary.json').read_text())
    assert all(r['results']['aime26']['n'] == 2 for r in result['steps'].values())


@pytest.mark.parametrize('mode', ['fail', 'crash', 'wrong-step'])
def test_failed_or_wrong_steps_never_look_complete(tmp_path, mode):
    root = checkpoints(tmp_path)
    (root / 'mode').write_text(mode)
    args = arguments(tmp_path, root)
    with pytest.raises(RuntimeError, match='Some checkpoint'):
        sweep_eval.sweep(args, evaluator=fake_evaluate)
    path, = args.out.glob('sweep_*/summary.json')
    result = json.loads(path.read_text())
    assert result['status'] == 'failed'
    assert result['steps']['20']['status'] == 'failed'
    if mode != 'wrong-step':
        assert result['steps']['10']['status'] == result['steps']['90']['status'] == 'complete'
    assert len(list(csv.DictReader(path.with_suffix('.csv').open()))) >= 3


@pytest.mark.parametrize('options', [
    ['--gpus', '0,0'], ['--gpus', ''], ['--gpus-per-step', '3'],
    ['--gpus-per-step', '1'], ['--code-tp', '4'], ['--nodes', '2'],
])
def test_invalid_gpu_layout_fails_before_workers(tmp_path, options):
    with pytest.raises(ValueError):
        sweep_eval.sweep(arguments(tmp_path, checkpoints(tmp_path), *options), evaluator=fake_evaluate)
    assert not (tmp_path / 'out').exists()


def test_concurrent_sweeps_cannot_share_output(tmp_path):
    args = arguments(tmp_path, checkpoints(tmp_path))
    with file_lock(args.out / '.sweep.lock'):
        with pytest.raises(RuntimeError, match='Another evaluation sweep'):
            sweep_eval.sweep(args, evaluator=fake_evaluate)


def test_evalplus_uses_the_step_specific_cache(tmp_path):
    cache = tmp_path / 'global_step_10/evalplus_cache'
    env = dict(os.environ, EVALPLUS_CACHE_DIR=str(cache),
               PYTHONPATH=str(run_eval.REPO / 'code_eval/coding/evalplus'))
    value = subprocess.check_output([
        sys.executable, '-c', 'from evalplus.data.utils import CACHE_DIR; print(CACHE_DIR)'],
        env=env, text=True).strip()
    assert value == str(cache)




def test_sigterm_stops_worker_and_separate_session_descendants(tmp_path):
    root = checkpoints(tmp_path, (10,))
    # Exercise the production sweep signal path with a child that starts its own session,
    # like vLLM evaluators do. The PID file synchronizes termination with a live child.
    script = tmp_path / 'interrupt_sweep.py'
    script.write_text('''import os, subprocess, sys, time
from pathlib import Path
from evaluation.sweep_eval import parse_args, sweep
def evaluate(args, **kwargs):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'], start_new_session=True)
    (args.out.parent / 'child.pid').write_text(str(child.pid))
    time.sleep(300)
if __name__ == '__main__':
    sweep(parse_args(), evaluator=evaluate)
''')
    env = dict(os.environ, PYTHONPATH=str(run_eval.REPO))
    args = [sys.executable, str(script), '--checkpoint-root', str(root), '--out', str(tmp_path / 'out'), '--gpus', '0,1']
    with (tmp_path / 'interrupt.log').open('w') as log:
        process = subprocess.Popen(args, env=env, stdout=log, stderr=log)
        child = None
        try:
            deadline = time.monotonic() + 15
            pid_file = tmp_path / 'out/child.pid'
            while not pid_file.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pid_file.exists(), (tmp_path / 'interrupt.log').read_text()
            child = psutil.Process(int(pid_file.read_text()))
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=15) != 0
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            summary, = (tmp_path / 'out').glob('sweep_*/summary.json')
            result = json.loads(summary.read_text())
            assert result['status'] == 'failed' and result['steps']['10']['status'] == 'cancelled'
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if child is not None and child.is_running():
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
