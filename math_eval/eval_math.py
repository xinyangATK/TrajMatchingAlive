import argparse
import os
import signal
import sys
import json
from math_verify import parse, verify
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.common import atomic_json, check_manifest, file_hash, model_identity, read_jsonl, validate_math
import copy


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s):
    left = "\\boxed{"
    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]
    except Exception:
        return None
    
def apply_chat_template(toker, messages, chat_template=None, enable_thinking=False):
    if chat_template is None:
        input_prompt = toker.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=enable_thinking)
    else:
        input_prompt = chat_template.format(prompt=messages[0]["content"])
    return input_prompt


def extract_boxed_content(text: str) -> str:
    """
    Extracts answers in \\boxed{}.
    """
    depth = 0
    start_pos = text.rfind(r"\boxed{")
    end_pos = -1
    if start_pos != -1:
        content = text[start_pos + len(r"\boxed{") :]
        for i, char in enumerate(content):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1

            if depth == -1:  # exit
                end_pos = i
                break

    if end_pos != -1:
        return content[:end_pos].strip()

    return "None"

def score_answer(response, ground_truth):
    answer = remove_boxed(last_boxed_only_string(response))
    if answer is None:
        return answer, False, None
    try:
        correct = bool(verify(parse("\\boxed{" + str(ground_truth) + "}"),
                              parse("\\boxed{" + answer + "}")))
        return answer, correct, None
    except Exception as exc:
        # One unparsable answer must not discard the other samples from this checkpoint.
        return answer, False, f"{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--output_file', required=True)
    parser.add_argument('--max_tokens', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top_p', type=float, default=1.0)
    parser.add_argument('--max_num_seqs', type=int, default=32)
    parser.add_argument('--n', type=int, default=1)
    parser.add_argument('--begin_idx', type=int, default=-1)
    parser.add_argument('--end_idx', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--enable_thinking', action='store_true')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.95)
    parser.add_argument('--tensor_parallel_size', type=int, default=0)
    parser.add_argument('--limit', type=int, default=-1)
    parser.add_argument('--summary_file')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Problems per durable generation batch; resume skips completed batches')
    args = parser.parse_args()
    if min(args.n, args.batch_size, args.max_tokens) < 1:
        parser.error('n, batch_size and max_tokens must be positive')
    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = Path(args.model_path)
    if not model.is_dir():
        from huggingface_hub import snapshot_download
        model = Path(snapshot_download(args.model_path))
    args.model_path = str(model.resolve())
    metadata = {k: v for k, v in vars(args).items() if k not in ('output_file', 'summary_file')}
    metadata.update(model=model_identity(model), dataset_sha256=file_hash(args.input_file),
                    evaluator_sha256=file_hash(__file__))
    manifest = output.with_suffix('.manifest.json')
    if output.exists() and not manifest.exists():
        raise ValueError(f'Existing results have no manifest; use a new output_file: {output}')
    check_manifest(manifest, metadata)
    inputs = read_jsonl(args.input_file)
    if args.begin_idx >= 0 and args.end_idx >= 0:
        inputs = inputs[args.begin_idx:args.end_idx]
    if args.limit > 0:
        inputs = inputs[:args.limit]
    if not inputs:
        raise ValueError('No math problems selected')
    rows = read_jsonl(output, repair_tail=True) if output.exists() else []
    if rows:
        validate_math(rows, inputs[:len(rows)], args.n)
    if len(rows) > len(inputs):
        raise ValueError('Cached results exceed the selected dataset')
    if len(rows) < len(inputs):
        import torch
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        llm = LLM(model=args.model_path, tokenizer=args.model_path,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  tensor_parallel_size=args.tensor_parallel_size or torch.cuda.device_count(),
                  max_num_seqs=args.max_num_seqs)
        for start in range(len(rows), len(inputs), args.batch_size):
            batch = inputs[start:start + args.batch_size]
            prompts = [apply_chat_template(tokenizer, [{'role': 'user', 'content': item['problem'] +
                       '\nPlease reason step by step, and put your final answer within \\boxed{}.'}],
                       enable_thinking=args.enable_thinking) for item in batch]
            # Explicit request seeds keep retries independent of earlier batches.
            params = [SamplingParams(temperature=args.temperature, top_p=args.top_p,
                      max_tokens=args.max_tokens, n=args.n, seed=args.seed)
                      for i in range(len(batch))]
            generations = llm.generate(prompts, sampling_params=params)
            if len(generations) != len(batch):
                raise ValueError('vLLM returned an incomplete math batch')
            with output.open('a') as f:
                for offset, (item, generation) in enumerate(zip(batch, generations)):
                    if len(generation.outputs) != args.n:
                        raise ValueError('vLLM returned the wrong number of math samples')
                    row = copy.deepcopy(item)
                    row.update(_index=start + offset, answer=str(item['answer']), model=args.model_path)
                    row['responses'] = [o.text.strip() for o in generation.outputs]
                    row['finish_reasons'] = [o.finish_reason for o in generation.outputs]
                    # Preserve the previous reported length definition: re-tokenize stripped text.
                    row['lengths'] = [len(tokenizer.encode(text, add_special_tokens=False)) for text in row['responses']]
                    scores = [score_answer(text, row['answer']) for text in row['responses']]
                    row['pred_answers'], row['acc_list'], row['scoring_errors'] = map(list, zip(*scores))
                    f.write(json.dumps(row) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                    rows.append(row)
    validate_math(rows, inputs, args.n)
    total = len(rows) * args.n
    correct = sum(sum(r['acc_list']) for r in rows)
    stats = dict(model=Path(args.model_path).name, model_path=args.model_path,
                 input_file=args.input_file, n_problems=len(rows), n=args.n,
                 max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                 seed=args.seed, total_preds=total, correct_preds=correct,
                 accuracy=correct / total,
                 pass_at_k=sum(any(r['acc_list']) for r in rows) / len(rows),
                 avg_length=sum(sum(r['lengths']) for r in rows) / total,
                 truncated=sum(r['finish_reasons'].count('length') for r in rows) / total,
                 scoring_errors=sum(sum(e is not None for e in r['scoring_errors']) for r in rows))
    for key in ('accuracy', 'pass_at_k', 'avg_length', 'truncated', 'scoring_errors'):
        print(f'{key}: {stats[key]}')
    print(f"Accuracy: {stats['accuracy']:.4f}")
    print(f"pass@{args.n}: {stats['pass_at_k']:.4f}")
    atomic_json(args.summary_file or output.with_suffix('.summary.json'), stats)


def _kill_descendants():
    """SIGKILL everything this process spawned, depth-first.

    vLLM's V1 engine runs in a spawned child process. Leaving through os._exit skips vLLM's own
    shutdown, so that child survives, gets reparented to init, and keeps its ~15 GB of GPU memory for
    good -- which then starves every later job on the same card. Reaping the children ourselves is
    what makes the hard exit safe.
    """
    import subprocess as _sp

    def children(pid):
        out = _sp.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
        return [int(c) for c in out if c.isdigit()]

    def walk(pid):
        for c in children(pid):
            walk(c)
            try:
                os.kill(c, signal.SIGKILL)
            except OSError:
                pass

    try:
        walk(os.getpid())
    except Exception:
        pass


if __name__ == '__main__':
    rc = 0
    try:
        main()
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    finally:
        _kill_descendants()
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(rc)
