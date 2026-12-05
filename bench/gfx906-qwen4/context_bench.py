from pathlib import Path
from queue import Empty, Queue
from random import Random
from statistics import median
from threading import Thread
import hashlib
import json
import os
import re
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get('STRATA_TOKENIZER_TOOLS', str(BASE.parents[1] / 'terminal/tools')))
from strata_tokenizer import Tokenizer

PREFIX = '<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
KEYS = ('KITE-2847', 'FJORD-6139', 'MAPLE-5026')

def tokenize(tokenizer, content):
    return tokenizer.encode(PREFIX + content + SUFFIX, parse_special=True)

def build_archive(tokenizer, length):
    rng = Random(610928 + length)
    compartments = ('registry', 'collector', 'scheduler', 'indexer', 'catalog', 'worker', 'preview')
    labels = ('cedar', 'willow', 'flint', 'marble', 'raven', 'delta', 'silver', 'harbor')
    intro = tokenizer.encode(PREFIX + 'Read the incident archive. The final question refers to three signed entries.\n',
                             parse_special=True)
    query = (
        '\nEnd of archive. Find the recovery codes from the signed entries for '
        + ', '.join(KEYS) + ' in this order. On the first line write CODES: followed by the three exact codes '
        'separated by commas. Then write a standalone Python function is_retryable(status, attempt) with a '
        'docstring and several example assertions. It returns True only when status is 429 or 503 and '
        '0 <= attempt < 3. Use a Python code block for the function and assertions.'
    )
    tail = tokenizer.encode(query + SUFFIX, parse_special=True)
    codes = {key: f'{rng.getrandbits(40):010X}' for key in KEYS}
    positions = {}
    filler = []
    for i in range(length // 14):
        comp = rng.choice(compartments)
        label = rng.choice(labels)
        detail = rng.choice(('reloaded descriptor', 'replayed audit record', 'renewed cache entry',
                             'validated manifest', 'stored revision', 'checked retention'))
        filler.append(f'Archive entry {i:05d}. {comp} {detail} for {label}-{rng.randrange(100, 999)}. '
                      f'Batch {rng.randrange(10000, 99999)} passed at offset {rng.randrange(10, 976)}.\n')
    pool = tokenizer.encode(''.join(filler), parse_special=False)
    cursor = 0
    tokens = list(intro)
    for key, fraction in zip(KEYS, (0.125, 0.5, 0.875)):
        positions[key] = int(length * fraction)
        need = positions[key] - len(tokens)
        tokens.extend(pool[cursor:cursor + need])
        cursor += need
        marker = f'\nSIGNED RECOVERY ENTRY. Incident {key}. The exact recovery code is {codes[key]}.\n'
        tokens.extend(tokenizer.encode(marker, parse_special=False))
    need = length - len(tail) - len(tokens)
    tokens.extend(pool[cursor:cursor + need])
    tokens.extend(tail)
    assert len(tokens) == length
    return tokens, codes, positions

def read_lines(pipe, out):
    for line in pipe:
        out.put((time.monotonic(), line.rstrip()))
    out.put((time.monotonic(), None))

def next_line(out, deadline, process, log):
    try:
        stamp, line = out.get(timeout=max(0.001, deadline-time.monotonic()))
    except Empty:
        raise RuntimeError(f'Timed out, engine status {process.poll()}. Log: {log}') from None
    if line is None or line.startswith('ERR '):
        raise RuntimeError(f'Engine status {process.poll()}. {line}. Log: {log}')
    return stamp, line

def main():
    tag, max_context = sys.argv[1], int(sys.argv[2])
    kv_resident = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    config_path = Path(os.environ['STRATA_CONTEXT_CONFIG'])
    config = json.loads(config_path.read_text())
    for option, variable in (('--prefill', 'STRATA_CONTEXT_CHUNK'), ('--kv', 'STRATA_CONTEXT_KV')):
        if value := os.environ.get(variable):
            config['args'][config['args'].index(option) + 1] = value
    executable = os.environ.get('STRATA_CONTEXT_EXE', config['exe'])
    args = [executable, *config['args'], '--max-context', str(max_context)]
    if kv_resident:
        args += ['--kv-resident', str(kv_resident)]
    env = dict(os.environ, **config['env'])
    trunk = config['args'][config['args'].index('--native') + 1]
    if trace := os.environ.get('STRATA_ROUTE_TRACE'):
        args += ['--dump-routing', str(Path(trace).resolve())]
    tokenizer = Tokenizer.from_gguf(trunk)
    jobs = [
        ('warmup', 'Write one line of Python that reverses a list.', 24),
        ('warmup2', 'Write a Python example implementing and testing a bounded retry decorator with backoff, then show additional usage examples.', 96),
        ('python', 'Implement a small Python LRU cache using an ordered dictionary. Include clean type hints, a constructor, get and put methods, and examples. Output the complete code.', 128),
        ('cxx', 'Implement a thread-safe bounded queue in modern C++. Include a complete example with two producers, a consumer, shutdown and tests. Output the complete code.', 128),
        ('review', 'Review this series of independent example assignments and write a Python function that replaces them with a dictionary keyed by index. Include validation, comments and tests.\n' + '\n'.join(f'example_{n} = {n*13%251}' for n in range(140)), 128),
    ]
    if os.environ.get('STRATA_ROUTE_TRACE'):
        prompts = json.loads((BASE / 'training-prompts.json').read_text())
        jobs = [(f'train{i:02d}', prompt, 128) for i, prompt in enumerate(prompts)]
    elif os.environ.get('STRATA_CONTEXT_EXTRA_WARMUP') == '1':
        assignments = '\n'.join(f'sample_{n} = {n*19%337}' for n in range(300))
        jobs.insert(2, ('warmup_prefill_3k',
                       'Write a Python function that compresses these assignments into a generated dictionary. Output code.\n'
                       + assignments, 32))
    prompt_length = int(os.environ.get('STRATA_CONTEXT_PROMPT_TOKENS', max_context - 512))
    assert 0 < prompt_length <= max_context - 192
    short_only = os.environ.get('STRATA_CONTEXT_PROBE_ONLY') == '1' or bool(os.environ.get('STRATA_ROUTE_TRACE'))
    archive = None if short_only else build_archive(tokenizer, prompt_length)
    cases = [(name, tokenize(tokenizer, q), limit, None) for name,q,limit in jobs]
    if archive:
        cases.append(('near_limit', archive[0], 192, archive[1]))
    logdir = Path(os.environ.get('STRATA_BENCH_LOGS', BASE / 'logs')).resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f'{tag}.engine.log'
    report = logdir / f'{tag}.json'
    data = {'tag': tag, 'max_context': max_context, 'kv_resident': kv_resident, 'args': args, 'results': []}
    if archive:
        data['long_recall'] = {'expected': archive[1], 'positions': archive[2]}
    def save():
        temp = report.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(report)
    out = Queue()
    with log.open('w') as stderr, subprocess.Popen(
        args, cwd=config['cwd'], env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=stderr, text=True, encoding='utf-8', bufsize=1
    ) as proc:
        Thread(target=read_lines, args=(proc.stdout, out), daemon=True).start()
        try:
            now = time.monotonic()
            while True:
                stamp, line = next_line(out, now + 160, proc, log)
                if line.startswith('INFO '):
                    data['info'] = line
                    print(tag, line, flush=True)
                if line.startswith('READY '):
                    assert int(line.split()[1]) == max_context, line
                    data['ready_seconds'] = round(stamp - now, 2)
                    save()
                    print(tag, line, 'ready_seconds', data['ready_seconds'], flush=True)
                    break
            for name, prompt, limit, codes in cases:
                msg = ','.join(map(str, prompt))
                print(tag, 'starting', name, len(prompt), flush=True)
                now = time.monotonic()
                proc.stdin.write(f'GEN {limit} {msg}\n')
                proc.stdin.flush()
                generated = []
                first = None
                while True:
                    stamp, line = next_line(out, now + (2700 if codes else 120), proc, log)
                    if line.startswith('T '):
                        if first is None:
                            first = stamp
                        generated.append(int(line.split()[1]))
                    elif line.startswith('DONE '):
                        fields = line.split()
                        n, _, prefill_ms, decode_ms = map(float, fields[1:5])
                        assert int(n) == len(generated) > 0 and decode_ms > 0 and prefill_ms > 0, line
                        response = tokenizer.decode(generated)
                        result = {
                            'task': name, 'prompt_tokens': len(prompt), 'generated': len(generated),
                            'prompt_sha256': hashlib.sha256(msg.encode('ascii')).hexdigest(),
                            'prefill_ms': prefill_ms, 'prefill_tok_s': round(1000*len(prompt)/prefill_ms, 2),
                            'decode_ms': decode_ms, 'tok_s': round(1000*n/decode_ms, 2),
                            'ttft_ms': round(1000*(first-now), 1), 'draft_accepted': int(fields[6]),
                            'draft_offered': int(fields[7]), 'tokens': generated, 'text': response,
                        }
                        if codes:
                            items = re.findall(r'(?i)\b[0-9a-f]{10}\b', response)
                            by_order = list(zip(codes.items(), [s.upper() for s in items]))
                            result['recall'] = {key: expected == got for (key,expected),got in by_order}
                            result['recall'] = {key: result['recall'].get(key, False) for key in codes}
                        data['results'].append(result)
                        save()
                        print(tag, json.dumps({k:v for k,v in result.items() if k not in ('tokens', 'text')}), flush=True)
                        break
                    elif line.startswith(('PP ', 'PREFILL ', 'PROGRESS ')) and codes:
                        print(tag, line, flush=True)
            code = [r['tok_s'] for r in data['results'] if r['task'] in ('python', 'cxx', 'review')]
            if code:
                print(tag, 'short code median', median(code), flush=True)
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

if __name__ == '__main__':
    main()
