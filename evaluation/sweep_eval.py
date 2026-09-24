"""Evaluate recent saved steps concurrently; one GPU per step, math then code."""
import copy
import csv
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import queue
import re
import signal
import traceback

import psutil

from evaluation import run_eval
from evaluation.common import atomic_json, file_hash, file_lock, fingerprint


def has_actor_weights(checkpoint):
    actor = checkpoint / 'actor'
    try:
        world = int(json.loads((actor / 'fsdp_config.json').read_text())['world_size'])
        return world > 0 and all(
            (shard := actor / f'model_world_size_{world}_rank_{rank}.pt').is_file()
            and shard.stat().st_size > 0
            for rank in range(world)
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def select_steps(root, selector):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Checkpoint root does not exist: {root}')
    available = sorted(int(match[1]) for path in root.iterdir()
                       if path.is_dir()
                       and (match := re.fullmatch(r'global_step_(0|[1-9]\d*)', path.name))
                       and has_actor_weights(path))
    selector = selector.strip()
    if selector == 'all':
        steps = available
    elif match := re.fullmatch(r'last:([1-9]\d*)', selector):
        steps = available[-int(match[1]):]
    else:
        steps = []
        for token in selector.split(','):
            parts = token.strip().split(':')
            if len(parts) not in (1, 3) or any(not p.isdigit() for p in parts):
                raise ValueError('Use --steps last:8, all, 10,20,90, or start:end:interval (inclusive)')
            numbers = list(map(int, parts))
            if len(numbers) == 1:
                steps += numbers
            else:
                start, end, interval = numbers
                if end < start or interval < 1:
                    raise ValueError('Step range needs end >= start and interval > 0')
                steps.extend(range(start, end + 1, interval))
    steps = sorted(set(steps))
    if not steps:
        raise ValueError(f'No checkpoint steps selected under {root}')
    missing = [s for s in steps if s not in available]
    if missing:
        raise FileNotFoundError(f'Requested checkpoint steps have missing/incomplete actor weights: {missing}')
    return steps


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def worker(args, gpu, jobs, events, evaluator):
    # Let the parent handle Ctrl-C and clean up all workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    while True:
        step = jobs.get()
        if step is None:
            return
        event = dict(step=step, gpus=gpu, pid=os.getpid(), started_at=timestamp())
        events.put(dict(event, status='running'))
        current = copy.copy(args)
        current.step = str(step)
        current.gpus = gpu
        current.download_lcb = False  # Prepared once by the parent.
        current.out = args.out / f'global_step_{step}'
        # EvalPlus cache writes are not atomic; isolate concurrent workers.
        os.environ['EVALPLUS_CACHE_DIR'] = str(current.out / 'evalplus_cache')
        try:
            output = evaluator(current, merge_lock=args.out / '.merge.lock')
            path = output / 'summary.json'
            result = json.loads(path.read_text())
            if (result['status'] != 'complete' or set(result['results']) != set(args.suites)
                    or result['config']['model']['step'] != step):
                raise ValueError(f'Wrong step or incomplete evaluation summary: {path}')
            event.update(status='complete', summary_file=str(path), results=result['results'])
        except Exception as exc:
            traceback.print_exc()
            event.update(status='failed', error=str(exc))
        events.put(dict(event, finished_at=timestamp()))


def flatten_metrics(value, prefix=''):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(flatten_metrics(item, f'{prefix}.{key}' if prefix else key))
    elif isinstance(value, (float, int)):
        result[prefix] = value
    return result


def persist(output, summary):
    atomic_json(output / 'summary.json', summary)
    rows = []
    for step, result in summary['steps'].items():
        base = dict(step=step, status=result['status'], error=result.get('error', ''),
                    summary_file=result.get('summary_file', ''))
        if result['status'] == 'complete':
            rows.extend(dict(base, suite=suite, **flatten_metrics(metrics))
                        for suite, metrics in result['results'].items())
        else:
            rows.append(dict(base, suite=''))
    fixed = ['step', 'status', 'suite', 'error', 'summary_file']
    columns = fixed + sorted({key for row in rows for key in row} - set(fixed))
    tmp = output / 'summary.csv.tmp'
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output / 'summary.csv')


def stop_workers(processes):
    """Also stop vLLM descendants, which create their own process sessions."""
    targets = []
    for process in processes:
        if not process.is_alive():
            continue
        try:
            parent = psutil.Process(process.pid)
            parent.suspend()  # Do not let it start another benchmark during cleanup.
            targets.extend(reversed(parent.children(recursive=True)))
            targets.append(parent)
        except psutil.NoSuchProcess:
            pass
    for target in targets:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            pass
    for process in processes:
        process.join(timeout=5)


def sweep(args, *, evaluator=run_eval.evaluate):
    if args.nodes != 1:
        raise ValueError('A checkpoint sweep uses one node; set NODES=1')
    if not args.suites or any(s not in (*run_eval.MATH, 'humaneval', 'mbpp', 'lcb') for s in args.suites):
        raise ValueError(f'Unknown/empty suites: {args.suites}')
    args.checkpoint_root = str(Path(args.checkpoint_root).expanduser().resolve())
    steps = select_steps(args.checkpoint_root, args.steps)
    groups = run_eval.gpu_groups(run_eval.resolve_gpus(args.gpus), args.gpus_per_step)
    for tp, enabled in [(args.math_tp, any(s in run_eval.MATH for s in args.suites)),
                        (args.code_tp, any(s not in run_eval.MATH for s in args.suites))]:
        if enabled:
            run_eval.gpu_groups(groups[0].split(','), tp)
    args.out = args.out.expanduser().resolve()
    if args.work_dir:
        args.work_dir = args.work_dir.expanduser().resolve()
    context = multiprocessing.get_context('spawn')
    with file_lock(args.out / '.sweep.lock', blocking=False), context.Manager() as manager:
        if 'lcb' in args.suites:
            run_eval.load_lcb(args)
        config = dict(vars(args), selected_steps=steps, gpu_groups=groups,
                      runner_hash=fingerprint({p.name: file_hash(p) for p in [
                          Path(__file__), Path(run_eval.__file__)]}))
        config = json.loads(json.dumps(config, default=str))
        output = args.out / f'sweep_{fingerprint(config)}'
        summary = dict(status='running', smoke_test=bool(args.limit), config=config,
                       started_at=timestamp(), steps={str(s): {'status': 'pending'} for s in steps})
        persist(output, summary)
        print(f'[sweep] {len(steps)} steps; GPU groups: {groups}; results: {output}', flush=True)
        # A crashed worker must not strand other workers on a Queue feeder lock.
        jobs, events = manager.Queue(), manager.Queue()
        groups = groups[:len(steps)]
        for step in steps:
            jobs.put(step)
        for _ in groups:
            jobs.put(None)
        processes = []
        old_term = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'Received signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            for gpu in groups:
                process = context.Process(target=worker, args=(args, gpu, jobs, events, evaluator))
                process.start()
                processes.append(process)
            # Drain final events even if all workers have exited.
            while True:
                try:
                    event = events.get(timeout=0.2)
                except queue.Empty:
                    if not any(p.is_alive() for p in processes):
                        break
                    continue
                summary['steps'][str(event['step'])] = event
                persist(output, summary)
                print(f"[sweep] step {event['step']}: {event['status']} on GPUs {event['gpus']}", flush=True)
            for process in processes:
                process.join()
            for result in summary['steps'].values():
                if result['status'] in ('pending', 'running'):
                    result.update(status='failed', error='Worker exited without completing this step')
            summary['worker_exit_codes'] = {str(p.pid): p.exitcode for p in processes}
            failed = any(r['status'] != 'complete' for r in summary['steps'].values())
            summary['status'] = 'failed' if failed or any(p.exitcode for p in processes) else 'complete'
        except BaseException as exc:
            summary.update(status='failed', error=str(exc) or type(exc).__name__)
            for result in summary['steps'].values():
                if result['status'] in ('pending', 'running'):
                    result.update(status='cancelled', error='Sweep interrupted')
            raise
        finally:
            stop_workers(processes)
            signal.signal(signal.SIGTERM, old_term)
            summary['finished_at'] = timestamp()
            persist(output, summary)
        if summary['status'] != 'complete':
            raise RuntimeError(f'Some checkpoint evaluations failed; see {output / "summary.json"}')
        print(f'[sweep] complete: {output / "summary.csv"}', flush=True)
        return output


def parse_args(argv=None):
    parser = run_eval.build_parser(checkpoints_only=True)
    parser.description = __doc__
    parser.set_defaults(math_tp=1, code_tp=1)
    parser.add_argument('--steps', default='last:8', help='last:N, all, comma-separated steps, or inclusive start:end:interval')
    parser.add_argument('--gpus-per-step', type=int, default=1, help='Disjoint GPU group size; default: one GPU per step, math then code')
    return run_eval.parse_args(argv, parser=parser)


if __name__ == '__main__':
    sweep(parse_args())
