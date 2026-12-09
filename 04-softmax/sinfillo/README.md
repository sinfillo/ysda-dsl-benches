# ThunderKittens softmax

FP32 softmax over the last dimension of a contiguous 2D CUDA tensor. The main
benchmark shape matches `babanovil/bench.ipynb`: 4096 x 4096.

From the repository root:

```bash
uv sync --frozen
git submodule update --init --recursive third_party/ThunderKittens
# Set CUDA_HOME in .env to a toolkit compatible with your PyTorch build.
CUDA_VISIBLE_DEVICES=0 uv run --frozen jupyter lab
```

Open `04-softmax/sinfillo/bench.ipynb`, or run:

```bash
uv run --frozen python 04-softmax/sinfillo/softmax_bench.py
uv run --frozen python 04-softmax/sinfillo/export_asm.py
```

The first call builds a cached C++20 extension. The headers use the same pinned
submodule as vector add. `THUNDERKITTENS_ROOT` can override its checkout.

The default runner uses a block of four warps per row. Each warp retains a
register vector, reduces its maximum and sum with TK, and shares its partial
reductions with the block. The vector length is 256, 1024, or 4096 for row widths
up to 1024, 4096, or 16384, respectively. Padding is negative infinity.

The online variant processes 256 elements per warp at a time, keeping a running
maximum and denominator. When the maximum increases, it rescales the existing
sum. A second pass computes the output. It supports arbitrary row widths within
the wrapper's integer limits and is the default fallback beyond 16384 columns.
Use `runner(x, True)` to select it explicitly.

Checks cover both variants, tile boundaries, empty shapes, large constant
inputs, a storage offset, NaN/infinity rows, invalid inputs and a non-default
stream. Compare against `torch.softmax` with rtol=1e-5 and atol=1e-6.

The common harness uses 25 warmups and 100 repeats with L2 cleared before each
sample. Baselines are eager PyTorch and torch.compile. The CUDA and Triton
softmax implementations in `babanovil` are currently TODO placeholders.
The CLI writes its local result to the ignored `results.h100.json`.

`export_asm.py` runs in a fresh process for shape 4096 x 4096, validates the
output and matches each dump to the kernel name recorded by the CUDA profiler.
`asm/thunderkittens` contains separate PTX and SASS listings for wide (1024
values per warp) and online (256 values per tile). The online kernel is selected
explicitly at the same shape so the two listings can be compared.
`asm/torch_compile` contains the selected Inductor kernel. Profiler traces go to
the ignored `profiles/` directory. The exporter prints tool versions and launch
details.

The recorded H100 run uses PyTorch 2.7.1+cu128, Triton 3.3.1 and CUDA Toolkit
12.9 from the host's working environment. The CUDA 13 environment in uv.lock
was not used for these measurements. The online fallback prioritizes support
for long rows and is substantially slower than PyTorch on the 65,537-column
case. This initial implementation has fixed launch configurations.

All 180 shape/mode checks and the special-value/stream checks passed. Compute
Sanitizer memcheck reported 0 errors. The exporter verified one GPU kernel
per call for the profiled TK and torch.compile runners.

Median latency in microseconds, with cold L2:

| Shape | TK default | TK online | PyTorch | torch.compile |
| --- | ---: | ---: | ---: | ---: |
| 512 × 1024 | 7.680 | 10.720 | 9.680 | 7.424 |
| 4096 × 4096 | 50.816 | 77.584 | 64.480 | 68.816 |
| 512 × 16384 | 38.976 | 111.520 | 35.328 | 37.760 |
| 128 × 65537 | 398.720 | 398.304 | 47.776 | 86.432 |
