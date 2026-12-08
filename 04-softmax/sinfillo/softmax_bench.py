import argparse
import json
import os
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from common.run import make_runner, run_benchmark
from common.inputs import make_inputs

SHAPES = [(512, 1024), (4096, 4096), (512, 16384), (128, 65537)]

def build_runner():
    tk_root = Path(os.environ.get("THUNDERKITTENS_ROOT", ROOT / "third_party/ThunderKittens"))
    include = tk_root / "include"
    if not (include / "kittens.cuh").is_file():
        raise FileNotFoundError("Run git submodule update --init --recursive third_party/ThunderKittens")
    major, minor = torch.cuda.get_device_capability()
    sm = 10 * major + minor
    if major == 8:
        macro, arch = "SM80", str(sm)
    elif sm in (90, 100, 103, 107, 120):
        macro, arch = f"SM{sm}", f"{sm}a"
    else:
        raise ValueError(f"Unsupported compute capability {major}.{minor}")
    return make_runner(
        "cuda", HERE / "thunderkittens_softmax.cu", entry="softmax",
        extra_include_paths=[str(include)],
        extra_cuda_cflags=["-std=c++20", "--expt-extended-lambda", f"-DKITTENS_{macro}",
                          f"-gencode=arch=compute_{arch},code=sm_{arch}",
                          f"-gencode=arch=compute_{arch},code=compute_{arch}"],
    )


def reference(x):
    return torch.softmax(x, dim=-1)


def implementations():
    raw = build_runner()
    return {"torch": reference,
            "torch_compile": make_runner("torch_compile", reference),
            "thunderkittens": raw,
            "tk_online": lambda x: raw(x, True)}


def check(raw):
    count = 0
    torch.manual_seed(42)
    for rows in (0, 1, 3, 5, 33):
        for cols in (0, 1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025,
                     4095, 4096, 4097, 16383, 16384, 16385, 65537):
            x = torch.randn((rows, cols), device="cuda") * 20
            for online in (False, True):
                torch.testing.assert_close(raw(x, online), reference(x), rtol=1e-5, atol=1e-6)
                count += 1
    for cols in (257, 4096, 16385):
        for value in (0., 10000., -10000.):
            x = torch.full((5, cols), value, device="cuda")
            for online in (False, True):
                torch.testing.assert_close(raw(x, online), reference(x), rtol=1e-5, atol=1e-6)
        x = torch.randn(5 * cols + 1, device="cuda")[1:].view(5, cols)
        for online in (False, True):
            torch.testing.assert_close(raw(x, online), reference(x), rtol=1e-5, atol=1e-6)
    x = torch.randn((5, 4097), device="cuda")
    x[0, :256] = -torch.inf
    x[1, :] = -torch.inf
    x[2, 0] = torch.inf
    x[3, 0] = torch.nan
    x[4, :256] = torch.nan
    for online in (False, True):
        torch.testing.assert_close(raw(x, online), reference(x), rtol=1e-5, atol=1e-6, equal_nan=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((7, 4097), device="cuda")
        torch.testing.assert_close(raw(x), reference(x), rtol=1e-5, atol=1e-6)
    for x in (torch.zeros(3, 5), torch.zeros(3, 5, device="cuda", dtype=torch.float16),
              torch.zeros(3, 5, device="cuda").T):
        try:
            raw(x)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    print(f"PASS: {count} shape/mode pairs, extreme constants, offset input, stream and input validation", flush=True)


def benchmark(impls):
    return run_benchmark(impls, inputs=lambda shape: make_inputs(shape), reference=reference,
                         shapes=SHAPES, flops=lambda shape: 5 * shape[0] * shape[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        impls = implementations()
        check(impls["thunderkittens"])
        if not args.check_only:
            results = benchmark(impls)
            (HERE / "results.h100.json").write_text(json.dumps({
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "results": [{"shape": s, "implementations": r} for s, r in results.items()]
            }, indent=2) + "\n")
