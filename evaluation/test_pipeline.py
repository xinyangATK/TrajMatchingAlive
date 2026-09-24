"""Regression checks for failures that used to produce successful-looking evaluations."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evaluation import run_eval
from evaluation.common import (atomic_json, check_manifest, file_hash, fingerprint, read_jsonl,
                               validate_code, validate_hf_model, validate_math)


def tiny_model(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (folder / name).write_text('{}')
    header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (folder / "model.safetensors").write_bytes(struct.pack('<Q', len(header)) + header + b'1234')
    return folder


def test_model_validation_rejects_config_only_and_truncated_weight(tmp_path):
    model = tiny_model(tmp_path / 'model')
    validate_hf_model(model)
    weight = model / 'model.safetensors'
    weight.write_bytes(weight.read_bytes()[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        validate_hf_model(model)
    weight.unlink()
    with pytest.raises(FileNotFoundError):
        validate_hf_model(model)


def test_tail_repair_does_not_hide_complete_corruption(tmp_path):
    path = tmp_path / 'samples.jsonl'
    path.write_text('{"x": 1}\n{"x":')
    assert read_jsonl(path, repair_tail=True) == [{'x': 1}]
    assert path.read_text() == '{"x": 1}\n'
    path.write_text('{"x": 1}\nBROKEN\n')
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path, repair_tail=True)


def test_manifest_and_protocol_isolation(tmp_path):
    first = {'checkpoint': 'step_10', 'n': 4}
    check_manifest(tmp_path / 'manifest.json', first)
    for changed in ({'checkpoint': 'step_20', 'n': 4}, {'checkpoint': 'step_10', 'n': 8}):
        assert fingerprint(changed) != fingerprint(first)
        with pytest.raises(ValueError, match='settings changed'):
            check_manifest(tmp_path / 'manifest.json', changed)


def test_subprocess_failure_propagates(tmp_path):
    with pytest.raises(RuntimeError, match='exited 17'):
        run_eval.run_command([sys.executable, '-c', 'raise SystemExit(17)'], tmp_path / 'err.log', os.environ)


def test_gpu_groups():
    assert run_eval.gpu_groups(['0', '1', '2', '3'], 2) == ['0,1', '2,3']
    assert run_eval.gpu_groups(['GPU-abc'], 1) == ['GPU-abc']
    with pytest.raises(ValueError):
        run_eval.gpu_groups(['0'], 2)


@pytest.mark.parametrize('explicit,visible,expected', [
    (' 6, 7 ', '0,1', ['6', '7']),
    ('GPU-abc', '', ['GPU-abc']),
    (None, '2,3', ['2', '3']),
    (None, None, ['0', '1']),
    ('', '0,1', None),
    (None, '', None),
    ('1,1', '0', None),
    (None, '1,1', None),
])
def test_gpu_selection_precedence_and_validation(monkeypatch, explicit, visible, expected):
    if visible is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    def detect(command, *, text):
        assert explicit is None and visible is None
        return '0\n1\n'
    monkeypatch.setattr(run_eval.subprocess, 'check_output', detect)
    if expected is None:
        with pytest.raises(ValueError, match='non-empty GPU pool without duplicates'):
            run_eval.resolve_gpus(explicit)
    else:
        assert run_eval.resolve_gpus(explicit) == expected


def test_aime26_snapshot_and_default_selection():
    data = run_eval.REPO / 'data/aime26/test.jsonl'
    rows = read_jsonl(data)
    assert [r['id'] for r in rows] == list(range(1, 31))
    assert len({r['problem'] for r in rows}) == 30
    assert all(isinstance(r['answer'], int) and 0 <= r['answer'] <= 999 for r in rows)
    # Pin the matching problem/answer variant, including upstream text transcriptions.
    assert file_hash(data) == 'de3e17455a11f7bc3475519d32643515902972835b537ae36f1a5cd64d9ea60f'
    assert rows[15]['answer'] == 178 and rows[24]['answer'] == 850
    assert run_eval.parse_args(['--model', 'unused']).suites == [
        'aime24', 'aime25', 'aime26', 'hmmt25_feb', 'hmmt25_nov', 'humaneval', 'mbpp']


def test_validators_reject_missing_and_wrong_samples():
    inputs = [{'problem': '1+1?', 'answer': '2'}]
    row = dict(inputs[0], responses=['2'] * 2, acc_list=[True] * 2,
               pred_answers=['2'] * 2, finish_reasons=['stop'] * 2)
    validate_math([row], inputs, 2)
    with pytest.raises(ValueError):
        validate_math([row], inputs, 3)
    with pytest.raises(ValueError):
        validate_math([dict(row, problem='wrong')], inputs, 2)
    scores = {'eval': {'a': [{}, {}]}, 'pass_at_k': {'base': {'pass@1': .5}, 'plus': {'pass@1': .5}}}
    validate_code([{'task_id': 'a'}] * 2, scores, ['a'], 2)
    with pytest.raises(ValueError):
        validate_code([{'task_id': 'a'}] * 2, scores, ['a', 'b'], 2)


def test_checkpoint_cache_requires_all_ranks_and_remerges_damage(tmp_path, monkeypatch):
    root = tmp_path / 'checkpoints'
    source = root / 'global_step_10/actor'
    tiny_model(source / 'huggingface')
    atomic_json(source / 'fsdp_config.json', {'world_size': 2})
    (root / 'latest_checkpointed_iteration.txt').write_text('10')
    (source / 'model_world_size_2_rank_0.pt').write_bytes(b'rank0')
    args = run_eval.parse_args(['--checkpoint-root', str(root), '--out', str(tmp_path / 'out')])
    calls = []
    def merge(cmd, log, env):
        calls.append(cmd)
        tiny_model(Path(cmd[cmd.index('--target_dir') + 1]))
    monkeypatch.setattr(run_eval, 'run_command', merge)
    with pytest.raises(ValueError, match='Missing FSDP'):
        run_eval.prepare_model(args, {})
    (source / 'model_world_size_2_rank_1.pt').write_bytes(b'rank1')
    model, identity = run_eval.prepare_model(args, {})
    run_eval.prepare_model(args, {})
    assert len(calls) == 1
    (model / 'model.safetensors').write_bytes(b'bad')
    run_eval.prepare_model(args, {})
    assert len(calls) == 2


@pytest.mark.parametrize('gpus,math_tp', [('0,1,2,3,4,5,6,7', 2), ('0', 1)])
def test_all_suites_are_validated_and_persisted(tmp_path, monkeypatch, gpus, math_tp):
    model = tiny_model(tmp_path / 'model')
    args = run_eval.parse_args(['--model', str(model), '--out', str(tmp_path / 'out'),
                               '--gpus', gpus, '--math-tp', str(math_tp),
                               '--limit', '1', '--math-n', '2', '--code-n', '2',
                               '--suites', ','.join((*run_eval.MATH, 'humaneval', 'mbpp', 'lcb'))])
    monkeypatch.setattr(run_eval, 'load_lcb', lambda args: ([SimpleNamespace(question_id='q1')], []))
    math_calls = []
    phases = []
    def fake(cmd, log, env, cwd=None):
        cmd = list(map(str, cmd))
        def arg(name):
            return cmd[cmd.index(name) + 1]
        if any('eval_math.py' in s for s in cmd):
            math_calls.append((Path(arg('--input_file')).parent.name, env['CUDA_VISIBLE_DEVICES']))
            assert arg('--tensor_parallel_size') == str(math_tp)
            item = read_jsonl(arg('--input_file'))[0]
            row = dict(item, responses=['x'] * 2, pred_answers=['x'] * 2,
                       acc_list=[False] * 2, finish_reasons=['length'] * 2)
            Path(arg('--output_file')).write_text(json.dumps(row) + '\n')
            atomic_json(arg('--summary_file'), {'accuracy': 0.0})
            phases.append('math:' + Path(arg('--input_file')).parent.name)
        elif 'evalplus.codegen' in cmd:
            assert sum(p.startswith('math:') for p in phases) == len(run_eval.MATH)
            assert arg('--top-p') == '1.0' and arg('--max-new-tokens') == '16384'
            ds = arg('--dataset')
            phases.append('generate:' + ds)
            key = 'HUMANEVAL_OVERRIDE_PATH' if ds == 'humaneval' else 'MBPP_OVERRIDE_PATH'
            task = read_jsonl(env[key])[0]['task_id']
            assert arg('--output-name') == 'samples'
            path = Path(arg('--root')) / ds / 'samples.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((json.dumps({'task_id': task, 'solution': 'pass'}) + '\n') * 2)
        elif 'evalplus.evaluate' in cmd:
            phases.append('score:' + arg('--dataset'))
            task = read_jsonl(arg('--samples'))[0]['task_id']
            atomic_json(arg('--output_file'), {'eval': {task: [{}, {}]},
                        'pass_at_k': {'base': {'pass@1': 0.0}, 'plus': {'pass@1': 0.0}}})
        else:
            phases.append('lcb')
            assert arg('--model') == 'Qwen3-4B-NonThinking'
            folder = Path(arg('--output-dir'))
            atomic_json(folder / 'samples_eval_all.json', [{'question_id': 'q1', 'output_list': ['x'] * 2,
                        'code_list': ['x'] * 2, 'graded_list': [False] * 2}])
            atomic_json(folder / 'samples_eval.json', [{'pass@1': 0.0, 'detail': {}}])
    monkeypatch.setattr(run_eval, 'run_command', fake)
    output = run_eval.evaluate(args)
    result = json.loads((output / 'summary.json').read_text())
    assert result['status'] == 'complete' and result['smoke_test']
    assert set(result['results']) == set(args.suites)
    # More math benchmarks than GPU groups: the fifth must still run and be persisted.
    groups = run_eval.gpu_groups(gpus.split(','), math_tp)
    assert sorted(math_calls) == sorted([
        (suite, groups[i % len(groups)]) for i, suite in enumerate(run_eval.MATH)])
    if len(groups) == 1:
        assert phases == [*('math:' + suite for suite in run_eval.MATH),
                          'generate:humaneval', 'score:humaneval', 'generate:mbpp', 'score:mbpp', 'lcb']


def test_failed_generation_never_marks_pipeline_complete(tmp_path, monkeypatch):
    model = tiny_model(tmp_path / 'model')
    args = run_eval.parse_args(['--model', str(model), '--out', str(tmp_path / 'out'), '--gpus', '0',
                               '--math-tp', '1', '--limit', '1', '--suites', 'aime24'])
    def fail(*a, **kw):
        raise RuntimeError('generation failed')
    monkeypatch.setattr(run_eval, 'run_command', fail)
    with pytest.raises(RuntimeError, match='generation failed'):
        run_eval.evaluate(args)
    summary, = args.out.glob('eval_*/summary.json')
    assert json.loads(summary.read_text())['status'] == 'failed'


def test_shell_wrappers_propagate_failure_from_any_cwd(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    python = bin_dir / 'python3'
    python.write_text('#!/bin/bash\nexit 19\n')
    python.chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + ':' + os.environ['PATH'])
    for script in ['math_eval/run_eval_math.sh', 'code_eval/scripts/run_evalplus.sh',
                   'code_eval/scripts/run_lcb_gen.sh']:
        result = subprocess.run(['bash', str(run_eval.REPO / script)], cwd=tmp_path, env=env)
        assert result.returncode == 19




def test_lcb_version_and_missing_data(tmp_path):
    args = run_eval.parse_args(['--model', 'unused', '--lcb-data', str(tmp_path)])
    with pytest.raises(FileNotFoundError, match='test6.jsonl'):
        run_eval.load_lcb(args)
    module = sys.modules['opd_lcb_data']
    assert module.ALLOWED_FILES['v6'] == ['test6.jsonl']
    assert len(module.ALLOWED_FILES['release_v6']) == 6
    (tmp_path / 'test6.jsonl').write_text('')
    with pytest.raises(ValueError, match='No problems'):
        run_eval.load_lcb(args)


def test_lcb_entrypoint_imports_with_eval_dependencies():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(run_eval.LCB) + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.check_call([sys.executable, '-c', 'import lcb_runner.runner.main'], env=env)


def test_math_scoring_exception_is_local(monkeypatch):
    from math_eval import eval_math
    def fail(*a):
        raise ValueError('bad expression')
    monkeypatch.setattr(eval_math, 'verify', fail)
    answer, correct, error = eval_math.score_answer('answer \\boxed{2}', '2')
    assert answer == '2' and correct is False and 'bad expression' in error


def test_math_resumes_after_interrupted_batch_without_duplicate_rows(tmp_path, monkeypatch):
    from math_eval import eval_math
    model = tiny_model(tmp_path / 'model')
    data, output = tmp_path / 'data.jsonl', tmp_path / 'samples.jsonl'
    data.write_text(''.join(json.dumps({'problem': f'{i}+1?', 'answer': '2'}) + '\n' for i in range(3)))
    monkeypatch.setattr(sys, 'argv', ['eval_math', '--model_path', str(model), '--input_file', str(data),
                        '--output_file', str(output), '--batch_size', '1', '--n', '2', '--tensor_parallel_size', '1'])
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]['content']
        def encode(self, text, **kwargs):
            return [1] * len(text)
    state = {'calls': 0, 'fail': True}
    class LLM:
        def __init__(self, **kwargs):
            pass
        def generate(self, prompts, sampling_params):
            state['calls'] += 1
            if state['fail'] and state['calls'] == 2:
                raise RuntimeError('interrupted')
            return [SimpleNamespace(outputs=[SimpleNamespace(text='\\boxed{2}', finish_reason='stop')
                                             for _ in range(p.n)]) for p in sampling_params]
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: Tokenizer())))
    with pytest.raises(RuntimeError, match='interrupted'):
        eval_math.main()
    assert len(read_jsonl(output)) == 1
    state['fail'] = False
    eval_math.main()
    assert [r['_index'] for r in read_jsonl(output)] == [0, 1, 2]
    assert state['calls'] == 4  # 2 initial calls plus the 2 unfinished problems.
    eval_math.main()
    assert state['calls'] == 4  # A completed run does not initialize generation again.
