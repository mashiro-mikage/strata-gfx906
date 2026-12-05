"""Rank Qwen4-35B-A3B's experts by route counts in a Strata --dump-routing file."""
from collections import Counter
from pathlib import Path
import struct
import sys

src, dest = map(Path, sys.argv[1:])
layers, experts, top_k = 40, 256, 8
record = struct.Struct('<ii8i32x')
counts = Counter()
for layer, k, *ids in record.iter_unpack(src.read_bytes()):
    if not (0 <= layer < layers and k == top_k and all(0 <= e < experts for e in ids)):
        raise ValueError(f'Invalid trace record at layer {layer}: {k} routes, IDs {ids}')
    counts.update((layer, e) for e in ids)
if not counts:
    raise ValueError('Empty routing trace')

pairs = sorted(((layer, expert) for expert in range(experts) for layer in range(layers)),
               key=lambda pair: -counts[pair])
header = struct.pack('<4s5I', b'STRP', 1, layers, experts, len(pairs), len(pairs))
dest.write_bytes(header + b''.join(struct.pack('<HH', *pair) for pair in pairs))
