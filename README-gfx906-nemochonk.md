# NemoChonk Compact on AMD gfx906

This branch carries a tested Radeon VII (gfx906) port of the native NemoChonk
.strata runtime, based on upstream Strata commit 1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2.
The tested model is NemoChonk-Nano-95B-A7B-Compact (35.53 GiB).

## Build

Use a ROCm/HIP installation with gfx906 support in both the compiler and the
BLAS libraries. The tests used a custom ROCm 7.14 build and gfx906 rocBLAS on
Linux. Set ROCM_PATH, HIP_PATH, PATH and the library paths for that installation.

    cmake -G Ninja -S engine/src/nemochonk/hip -B build-gfx906 \
      -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx906 \
      -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH"
    cmake --build build-gfx906 --target ncx -j2

The ncx target produces build-gfx906/strata-nemochonk.

## Settings

Two gfx906 compatibility fixes use the signed byte dot4 instruction and return
the correct logical 32-lane ballot on wave64. The optional S3 decoder uses
v_perm_b32 in place of a 16 KiB shared-memory lookup table. It is enabled only
on gfx906 with NCX_GFX906_S3_PERM=1. NCX_POOL_HEAT_VICTIM=1 optionally chooses
the least-used expert of an appropriate slot size in the overlapping decode
path, with LRU as the tie-breaker. It requires NCX_POOL_HEAT=1.

The measured text-generation configuration was:

    export NCX_GFX906_S3_PERM=1 NCX_POOL_HEAT=1 NCX_POOL_HEAT_VICTIM=1
    export NCX_POOL_FUSE=0 NCX_OVERLAP=0 NCX_NO_GRAPH=1
    export NCX_EXP_I8=2 NCX_TRUNK_DP=1 NCX_NO_WY=1 NCX_SPEC_MTP=0
    MODEL=/path/to/NemoChonk-Nano-95B-A7B-Compact.strata
    build-gfx906/strata-nemochonk bench --model "$MODEL" \
      --ctx 4096 --tmax 512 --vram-gib 15.2 --ram-gib 32 --spec 0 \
      --prompts prompts.json --ids 512,2048 --gen 128

The prompts JSON is an array of objects with an ids array of model token IDs.
32 GiB is the pinned-RAM budget, with an actual full expert allocation of
30.72 GiB. Leave sufficient system RAM for the OS and application. An installed
capacity of 48 GB was sufficient on the test machine. DMTP-5 was slower on
this workload, so the recommended configuration leaves it unloaded.

## Measurements

One Radeon VII 16 GiB, Xeon W-2125, 48 GB DDR4-2666 ECC RDIMM, Linux and
custom ROCm 7.14. Results are specific to this device and these prompts.

- The S3/S3 single-token microbenchmark of the initial patch measured 110.7 us
  with the shared-memory LUT and 101.8 us with direct byte permutation.
- Two short prompts (English code and Japanese prose, 256 generated tokens
  each, 4K context, DMTP-5 loaded for the spec2 comparison) measured 37.3 tok/s
  plain / 38.0 tok/s speculative with 24 GiB pinned RAM, and 44.1 tok/s plain /
  39.3 tok/s speculative with all 30.72 GiB pinned. Both greedy output sequences
  matched their speculative counterparts within each run.
- With the draft unloaded, the 4K bench measured 41.06 tok/s at 24 GiB
  pinned RAM and 43.82 tok/s with all experts pinned. The engine's SSD reads
  counter dropped from 1087 to zero. The counter counts accesses outside
  the pinned tier, including accesses satisfied by the OS page cache.

| Context capacity | Average prefill | Cumulative prefill time | Decode at about 1K | Decode near capacity |
|---|---:|---:|---:|---:|
| 128K | 182.5 tok/s | 717.5 s | 40.21 tok/s | 33.24 tok/s |
| 256K | 168.7 tok/s | 1553.0 s | 38.61 tok/s | 34.52 tok/s |

The long-context runs used the native longctx command with tmax 512 and a
262144-token corpus made by tokenizing the repository's technical Markdown
documents in filename order. Each checkpoint generated 64 tokens, and the
last checkpoint left room for exactly 64 new tokens. The workloads were text
only. Long-context accuracy, vision, and other GPU targets were not validated.

The optional cache policy reduced transfer traffic by about 5% in the earlier
24 GiB pinned-RAM decode tests. Its speed was variable; it remains opt-in.
