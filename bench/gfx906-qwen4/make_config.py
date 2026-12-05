"""Create a reproducible Strata native-engine config for the gfx906 benchmarks."""
from pathlib import Path
import argparse
import json

def existing(value):
    path = Path(value).expanduser().resolve(strict=True)
    return str(path)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary', required=True, type=existing)
parser.add_argument('--trunk', required=True, type=existing)
parser.add_argument('--ple', required=True, type=existing)
parser.add_argument('--pack', required=True, type=existing)
parser.add_argument('--mtp', required=True, type=existing)
parser.add_argument('--preset', choices=('baseline', 'tuned', 'long', 'calibration'), required=True)
p = parser.parse_args()

base = Path(__file__).resolve().parent
baseline = p.preset == 'baseline'
calibration = p.preset == 'calibration'
long = p.preset == 'long'
profile = base / ('expert-profile-40x256.bin' if baseline or calibration else 'expert-profile-gfx906-coding.bin')
env = {'HIP_VISIBLE_DEVICES': '0', 'ROCR_VISIBLE_DEVICES': '0', 'STRATA_KV_GROW': '0',
       'STRATA_MMVQ_WAVE_R': '1' if baseline else '2',
       'STRATA_GFX906_QWEN4_FUSED_GU': '0' if baseline or calibration else '1'}
if long:
    env.update(STRATA_SELECT_SIMT='2', STRATA_SELECT_ALT_MIN_TOKENS='32768',
               STRATA_GFX906_ATTN_QUERY_SWIZZLE='1', STRATA_GFX906_ATTN_REDUCE12='1')

args = ['--serve', '--pack', p.pack, '--native', p.trunk, '--ple-gguf', p.ple, '--ple-io', 'mmap',
        '--mtp', p.mtp, '--spec', '2', '--expert-profile', str(profile),
        '--expert-cache', 'auto', '--resident-experts', '--ram-keep-gib', '4',
        '--vram-reserve-mib', '1100', '--adapt-every', '0', '--prefill', '8192' if long else ('512' if calibration else '4096'),
        '--conversation-cache-mib', '0', '--kv', 'int8', '--pcie-frac', '0.20']
print(json.dumps({'exe': p.binary, 'cwd': str(Path.cwd()), 'args': args, 'env': env}, indent=2))
