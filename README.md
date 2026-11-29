# xoshiro128++ on the AMD XDNA 2 NPU

A small, standalone example of a random number generator on the AMD XDNA 2
NPU (npu2); tested on Strix (Ryzen AI 9 HX PRO 370). Written with IRON from
[mlir-aie](https://github.com/Xilinx/mlir-aie). Each lane of each compute tile
runs its own xoshiro128++ 1.0 stream (Blackman and Vigna, 2019), and a CPU
reference checks every output bit for bit.

## Layout

- 32 compute tiles: 8 columns x 4 rows.
- 128 lanes per tile, as 8 vectors of 16 lanes: 4,096 streams in all.
- In each column the memory tile splits one input object into the 4 tiles'
  states and joins their 4 outputs into one output object. ObjectFifos have
  depth 2.
- One call gives 32 words per lane (524,288 bytes in all) and returns the
  advanced states. No state stays on the tiles between calls: the host passes
  the returned states into the next call.

Per tile, the input is s0, s1, s2, s3 of the 128 lanes (2,048 bytes). The
output is 32 words per lane, step-major (word k of lane l at index
k * 128 + l; 16,384 bytes), then the advanced states in the input's layout
(2,048 bytes).

## Files

- `xoshiro128pp.h`: the generator on 16-lane `uint32` vectors.
- `kernel.cc`: the per-tile kernel.
- `xoshiro_rng.py`: the IRON design, the host loop and the self-check.
- `reference.py`: the CPU reference: seeding, a NumPy xoshiro128++ over all
  lanes, and a scalar one.

## Seeding

Lane `l` of tile `t` (tile `t = 4 * column + row`) starts SplitMix64 at
`(seed << 32) | (t << 16) | l`. Its first two 64-bit outputs `a` and `b`
give `s0, s1, s2, s3` = low and high halves of `a`, then of `b`. If all four
are zero, the next two outputs are used instead.

## How to run

With the mlir-aie Python environment active (IRON, the Peano compiler and
XRT's Python bindings on the path):

```
python xoshiro_rng.py                  # 64 calls, seed 20261113
python xoshiro_rng.py --calls 1024 --seed 0
```

The first run builds the design. The script prints `PASS` or the first
mismatch, and exits non-zero on failure.

## What the self-check covers

- Every word of every call and every returned state, compared with the CPU
  reference.
- Continuity across calls: the reference runs one unbroken stream per lane
  from the seed, so call `i` must give that stream's words `32 i` to
  `32 i + 31`.
- The published test vector: one more call with lane 0 set to state
  (1, 2, 3, 4), whose first 10 words must equal the published xoshiro128++
  outputs.

The self-check shows the NPU computes xoshiro128++ exactly. The statistical
verification of the NPU output (PractRand to 4 TB, TestU01 BigCrush, hwd) is
in the report: https://doi.org/10.5281/zenodo.24615832

## License

Apache License v2.0 with LLVM Exceptions; see `LICENSE`.

Written with the help of an AI assistant (Claude, Anthropic); the author directed the work, ran it on the hardware and checked it.
