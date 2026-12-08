# Strata on gfx906 for Qwen4-35B-A3B

This build targets the native Qwen4 engine with the `q4_lite` geometry and uses Strata v0.2.29 at commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`. The benchmarks use one Radeon VII 16 GiB and ROCm 7.14. [Upstream release](https://github.com/Niko1221/Strata/releases/tag/v0.2.29)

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

The tuning switches are `STRATA_MMVQ_WAVE_R=2` for the two-row wave64 path and `STRATA_GFX906_QWEN4_FUSED_GU=1` for fused Q4_K gate/up during short verification windows. Both switches apply to gfx906 builds.

## Running GSQ-RCO

The v0.2.29 engine reads the ISTA-DASLab GGUFs on gfx906. Build it with the same settings above. Prepare the GSQ-RCO trunk with the upstream splitter and make its native pack with the BF16 compatibility option. Use the existing n-gram shard as the PLE input if it is available. The A/B below shares the UD-Q4_K_XL IQ4_NL table and uses the updated 2026-12-07 Qwen MTP packed with IQ4_NL experts and a four-token MTP window. [Upstream model setup](https://github.com/Niko1221/Strata/blob/v0.2.29/docs/QWEN4_35B.md#14-ista-das-gsq-rco-files-iq2_s-iq3_xxs-iq3_s) · [ISTA-DASLab GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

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
