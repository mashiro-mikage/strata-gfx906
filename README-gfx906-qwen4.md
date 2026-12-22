# Strata on gfx906 for Qwen4-35B-A3B

This branch targets the native Qwen4 engine with the `q4_lite` geometry and is based on Strata v0.2.37 (engine 0.1.89) at commit `7c98495a367b22cd968bb46f0a474058dbaf377b`. The current tests use one Radeon VII 16 GiB, Xeon W-2125, 48 GB DDR4 ECC and ROCm 7.14 on Linux. The earlier v0.2.28 and v0.2.29 results are retained below. [Upstream release](https://github.com/Niko1221/Strata/releases/tag/v0.2.37)

## Build

Source an environment that selects ROCm for gfx906, including the gfx906 rocBLAS library and its Tensile data. Run these commands at the repository root.

```bash
compiler="$ROCM_PATH/lib/llvm/bin"
cmake -S engine -B build-gfx906 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
  -DSTRATA_BUILD_LING32=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DCMAKE_C_COMPILER="$compiler/clang" -DCMAKE_CXX_COMPILER="$compiler/clang++" \
  -DCMAKE_HIP_COMPILER="$compiler/clang++"
cmake --build build-gfx906 --target strata -j 4
```

The [gfx906 build report for Qwen4](https://github.com/Niko1221/Strata/issues/8140) describes the HIP compatibility fixes. The multi-row wave64 kernel follows the approach measured in [Strata issue #7271](https://github.com/Niko1221/Strata/issues/7271).

The tuning switches are `STRATA_MMVQ_WAVE_R=2` for the two-row wave64 path and `STRATA_GFX906_QWEN4_FUSED_GU=1` for fused Q4_K gate/up during short verification windows. On v0.2.37, `STRATA_MMVQ_WAVE_R_MINOUT=2048` was used to retain the earlier row threshold. These switches apply to gfx906 builds.

## v0.2.37 validation on GSQ-RCO Q3_K_XXS

The model, PLE table, MTP pack, expert profile and 256K context limit were
held constant. The new engine retains the fork's opt-in K-quant INT8 prefill
and incorporates the upstream Q3_K scale-decode and Q2_K/Q3_K down-kernel
changes ([#10239](https://github.com/Niko1221/Strata/pull/10239),
[#10240](https://github.com/Niko1221/Strata/pull/10240)).

The current service uses these settings in addition to the normal Qwen4
native model, pack, PLE table and MTP paths:

```bash
export STRATA_MMVQ_WAVE_R=2 STRATA_MMVQ_WAVE_R_MINOUT=2048
export STRATA_GFX906_QWEN4_FUSED_GU=1 STRATA_EXPERT_I8_KQUANTS=2
export STRATA_KV_GROW=0 STRATA_SELECT_SIMT=2
export STRATA_GFX906_ATTN_QUERY_SWIZZLE=1 STRATA_GFX906_ATTN_REDUCE12=1
```

The engine was run with `--kv int8 --max-context 262144 --prefill 8192
--spec 4 --expert-cache auto --resident-experts --ram-keep-gib 4
--vram-reserve-mib 1100 --adapt-every 0 --pcie-frac 0.20
--conversation-cache-mib 0 --ple-io mmap` and the bundled coding expert
profile. The new automatic KV-resident planner selected 65,536 resident
cells out of 262,144 and moved the remaining KV to host RAM. Its startup
report estimates 1.93 GiB of VRAM freed and 2.58 GiB of host RAM needed.
This allowed every routed expert to stay in VRAM.

| Measurement | v0.2.29 (engine 0.1.77) | v0.2.37 (engine 0.1.89) |
|---|---:|---:|
| Resident experts | 8,215/10,240 | 10,240/10,240 |
| Short-prompt prefill | 713.9 tok/s | 666.8 tok/s |
| Short-prompt decode | 106.5 tok/s | 108.9 tok/s |
| 8K prefill | 975.2 tok/s | 1,009.0 tok/s |
| 8K decode | 113.8 tok/s | 126.8 tok/s |
| 24K prefill | 962.5 tok/s | 994.2 tok/s |
| 24K decode | 114.6 tok/s | 117.4 tok/s |
| 261,632-token prefill | 927.2 tok/s | 949.8 tok/s |
| Decode after 261,632 input tokens | 88.5 tok/s | 91.3 tok/s |
| Three archive codes recovered at 256K | 3/3 | 3/3 |

The short-prompt rows aggregate six requests of 785 to 807 input tokens
with 448 generated tokens each. The 8K and 24K archive runs each generated
192 tokens. These pairs were measured on the same day. The 256K baseline is
the earlier run of the same model, MTP pack, settings and archive prompt
(SHA-256 of the comma-separated token IDs:
`b65811e49e13ca281f2fb75bf6ef4a917e00cefc8937b32c6af052816911769b`).
The new 256K run read 261,632 tokens in 275.47 seconds.

With the new planner disabled (`STRATA_KV_AUTO_RESIDENT=0`), 8,215 of
10,240 experts were resident and the same six short requests measured
567.0 tok/s prefill and 97.9 tok/s decode. The automatic plan performed
better on this hardware. Prompt routing logs also confirmed INT8 use for
40/40 layers on the new build with this model.

### Coding quality and API smoke test

The same 36 evenly spaced HumanEval+ v0.1.10 tasks were regenerated on
both engines, with high reasoning, temperature 0, seed 17 and an output cap
of 4,096 tokens. Input IDs were checked against the previous prompt
hashes. The evaluator ran generated code without network access.

| Measurement | v0.2.29 | v0.2.37 |
|---|---:|---:|
| HumanEval base tests | 34/36 | 33/36 |
| HumanEval+ base and extra tests | 33/36 | 32/36 |
| Aggregate prefill | 708.3 tok/s | 708.4 tok/s |
| Aggregate decode | 112.1 tok/s | 124.0 tok/s |
| Reached output limit | 2/36 | 1/36 |

The new version improves aggregate decode by 10.6% on this coding set
and passes one fewer task in each evaluation. These are single greedy
runs on this sample, and performance and answers can vary by prompt.

The gfx906 build passed the Q2_K, Q3_K and IQ4_XS-down GPU parity tests
and the opt-in, rollback and exact-mode dispatch checks. Six targeted
CPU tests passed (K-quant dispatch, Q3_K scale decode, CPU expert pool,
auto KV spill, the prefill pool tracker and async expert promotion).
The v0.2.37 server served the 256K configuration with the existing
model aliases and authenticated API; unauthenticated models requests
returned HTTP 401, and text plus two synthetic color images were
answered correctly. Other GPU architectures and the full repository
test suite were not revalidated for this fork update.

## Running GSQ-RCO

The v0.2.29 engine reads the ISTA-DASLab GGUFs on gfx906. Build it with the same settings above. Prepare the GSQ-RCO trunk with the upstream splitter and make its native pack with the BF16 compatibility option. Use the existing n-gram shard as the PLE input if it is available. The A/B below shares the UD-Q4_K_XL IQ4_NL table and uses the updated 2026-12-07 Qwen MTP packed with IQ4_NL experts and a four-token MTP window. [Upstream model setup](https://github.com/Niko1221/Strata/blob/v0.2.29/docs/QWEN4_35B.md#14-ista-das-gsq-rco-files-iq2_s-iq3_xxs-iq3_s) · [ISTA-DASLab GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

### INT8 prefill on gfx906

For the built-in Qwen4 geometry, set `STRATA_EXPERT_I8_KQUANTS` to 2 in the engine environment to use INT8 prefill for eligible Q2_K and Q3_K experts. A value of 1 selects Q3_K only. With the variable unset or set to 0, these formats use the original prefill path. Setting `STRATA_EXACT` or `STRATA_Q4_ARCH_EXACT` to 1 also keeps the original path for these formats.

The separate `STRATA_EXPERT_I8_IQ4XS_DOWN=1` switch enables INT8 for eligible IQ4_XS down projections. This was used for the Q4_K_S experiment, where 27 of 40 layers used INT8. It defaults to off and respects the exact-mode switches. INT8 prefill can change generated text by rounding the prompt computations differently.

The implementation builds on the upstream Q3_K and Q2_K prefill proposals and reuses the IQ4_XS down projection approach. [Q3_K](https://github.com/Niko1221/Strata/pull/9914) · [Q2_K](https://github.com/Niko1221/Strata/pull/9921) · [IQ down](https://github.com/Niko1221/Strata/pull/8738)

#### Q3_K with INT8 prefill (v0.2.29)

We tested the published engine build on one Radeon VII with ROCm 7.14 and compared it with the original prefill path. Both runs used the same GSQ-RCO Q3_K trunk, a 256K limit, and the same four-token MTP setup. We drew 36 evenly spaced tasks from HumanEval+ v0.1.10. Each coding prompt had 780 to 808 input tokens, high reasoning, greedy decoding, and a 4,096-token output cap. The INT8 run used all 40 routed-expert layers without the few-row fallback.

| Measurement | FP16 prefill | INT8 prefill |
| --- | ---: | ---: |
| HumanEval base tests | 32/36 | 33/36 |
| HumanEval+ base and extra tests | 32/36 | 33/36 |
| Median time to first token | 2.71 s | 1.13 s |
| Coding prompt prefill | 294.7 tok/s | 716.2 tok/s |
| Coding output decode | 97.4 tok/s | 97.7 tok/s |
| Prefill for the same 261,632-token archive | 818.3 tok/s | 923.8 tok/s |
| Codes recovered from the archive | 3/3 | 3/3 |

On the extra tests, 0 tasks passed only with FP16 prefill and 1 passed only with INT8 prefill. The output cap was reached on 2 FP16 and 3 INT8 replies. The long-context baseline comes from a previous run of the same Q3_K model, prompt, and settings.

### Paired code quality and speed on v0.2.29

We ran all 164 HumanEval+ v0.1.10 exercises once per model, with low reasoning, greedy decoding and a 1,024-token output limit. The same prompts, binary and draft pack were used for both. The evaluator ran the Python solutions in a container without network access. [HumanEval+ benchmark](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)

| Measurement | Unsloth UD-Q4_K_XL | ISTA-DASLab GSQ-RCO IQ3_XXS |
| --- | ---: | ---: |
| HumanEval pass@1 | 151/164 (92.1%) | 149/164 (90.9%) |
| HumanEval+ pass@1 | 143/164 (87.2%) | 140/164 (85.4%) |
| Decode over the 164 exercises | 67.5 tok/s | 92.5 tok/s |
| Prefill for 261,632 input tokens | 899.5 tok/s | 779.7 tok/s |

UD solved three more exercises on the extended tests. Eight exercises passed only on UD, and five passed only on GSQ-RCO. The decode rate includes the reasoning tokens. The prefill row uses a separate 256K archive test, where both models retrieved all three codes.

## Reproducing the v0.2.28 UD benchmarks

Download the two UD-Q4_K_XL shards and the Q8_0 MTP GGUF from Unsloth revision `85a5118`. Run these commands in a Python environment with NumPy and regex (`python3 -m pip install numpy regex`). [Model files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) · [SHA-256 sums](bench/gfx906-qwen4/model-sha256.txt)

```bash
bench="$PWD/bench/gfx906-qwen4"
model_dir="/path/to/the/three/ggufs"
work="$PWD/qwen4-bench-data"
tools="$PWD/terminal/tools"
mkdir -p "$work"
(cd "$model_dir" && sha256sum -c "$bench/model-sha256.txt")

trunk="$work/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf"
ple="$model_dir/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
python3 -B "$tools/qwen4_split_gguf.py" \
  --gguf "$model_dir/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --out "$trunk"
python3 -B "$tools/iq_pack.py" --gguf "$trunk" --out "$work/pack" --compat-bf16
python3 -B "$tools/qwen4_mtp_rt.py" \
  --gguf "$model_dir/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$work/mtp"

for preset in baseline tuned long; do
  python3 -B "$bench/make_config.py" --preset "$preset" --binary build-gfx906/strata \
    --trunk "$trunk" --ple "$ple" --pack "$work/pack" --mtp "$work/mtp" \
    > "$work/$preset.json"
done
export STRATA_BENCH_LOGS="$work/logs"
```

For short prompts, alternate the `baseline` and `tuned` presets in A/B/B/A order. Each process warms up with two short prompts and a fresh 3,120-token prompt before measuring three coding requests.

```bash
STRATA_CONTEXT_CONFIG="$work/baseline.json" STRATA_CONTEXT_PROBE_ONLY=1 \
  STRATA_CONTEXT_EXTRA_WARMUP=1 python3 -B "$bench/context_bench.py" 4k-a1 4096
STRATA_CONTEXT_CONFIG="$work/tuned.json" STRATA_CONTEXT_PROBE_ONLY=1 \
  STRATA_CONTEXT_EXTRA_WARMUP=1 python3 -B "$bench/context_bench.py" 4k-b1 4096
STRATA_CONTEXT_CONFIG="$work/tuned.json" STRATA_CONTEXT_PROBE_ONLY=1 \
  STRATA_CONTEXT_EXTRA_WARMUP=1 python3 -B "$bench/context_bench.py" 4k-b2 4096
STRATA_CONTEXT_CONFIG="$work/baseline.json" STRATA_CONTEXT_PROBE_ONLY=1 \
  STRATA_CONTEXT_EXTRA_WARMUP=1 python3 -B "$bench/context_bench.py" 4k-a2 4096
```

For long prompts, use the same deterministic archive at each context limit. Prefill and decode speeds are engine timings, and time to first token is measured at the native protocol client.

```bash
STRATA_CONTEXT_CONFIG="$work/tuned.json" python3 -B "$bench/context_bench.py" 256k-base 262144
STRATA_CONTEXT_CONFIG="$work/long.json" python3 -B "$bench/context_bench.py" 256k-tuned 262144
STRATA_CONTEXT_CONFIG="$work/long.json" python3 -B "$bench/context_bench.py" 128k-tuned 131072
```

The baseline uses a round-robin expert ranking and the original wave and gate/up paths in the same build. The tuned preset uses the profiled expert ranking, the two-row wave64 path and the opt-in fused Q4_K gate/up path. The long preset adds a maximum prefill chunk of 8192, the tiled QSA scorer from 32,768 tokens and the gfx906 INT8 attention switches.

### Expert profile provenance

The bundled coding profile ranks expert pairs by observed route counts from 12 calibration prompts in [training-prompts.json](bench/gfx906-qwen4/training-prompts.json). It was collected on the earlier v0.2.27-based build with a neutral startup ranking, two wave64 output rows, the default gate/up path, prefill chunk 512 and 128 generated tokens per prompt. To generate a fresh profile with your current binary, run the trace and ranking tools.

```bash
python3 -B "$bench/make_config.py" --preset calibration --binary build-gfx906/strata \
  --trunk "$trunk" --ple "$ple" --pack "$work/pack" --mtp "$work/mtp" \
  > "$work/calibration.json"
STRATA_CONTEXT_CONFIG="$work/calibration.json" STRATA_ROUTE_TRACE="$work/coding.trace" \
  python3 -B "$bench/context_bench.py" coding-trace 4096
python3 -B "$bench/rank_trace.py" "$work/coding.trace" "$work/coding-profile.bin"
```

The bundled profile preserves the exact ranking used for the benchmarks below.

## v0.2.28 tuning measurements

### Short code generation at 4K

| Preset | Decode median |
| --- | ---: |
| Baseline | 57.7 tok/s |
| Tuned | 96.3 tok/s |

Each arm ran twice, with three coding prompts and 128 generated tokens per prompt. The table takes the median of each run and then the median across runs.

### Long prompt reading

| Context | Preset | Input tokens | Prefill | Decode | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| 256K | Tuned | 261,632 | 360.7 s (725.4 tok/s) | 65.0 tok/s | 3/3 |
| 256K | Long | 261,632 | 291.0 s (899.2 tok/s) | 64.6 tok/s | 3/3 |
| 128K | Long | 130,560 | 139.8 s (934.1 tok/s) | 70.3 tok/s | 3/3 |

Each long row is one run. Both 256K rows use the same synthetic archive and the same binary. Recall checks the exact three codes embedded at 12.5%, 50% and 87.5% of the archive. The KV cache was int8 and fully resident in VRAM.

The recorded output may change with the expert residency, chunk boundaries and attention configuration. The evaluation covers code throughput and recovery-code recall.

[Per-run measurements](bench/gfx906-qwen4/results-v0.2.28.json)
