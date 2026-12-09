"""Export H100 (or the selected GPU's) softmax assembly for one exact shape.

Run in a fresh process so torch.compile has only this specialization.
"""
import argparse
import gc
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone

import torch
import triton
from torch._inductor.runtime.triton_heuristics import CachingAutotuner

from softmax_bench import HERE as BENCH_DIR, ROOT, implementations as make_implementations, reference as softmax_reference
from common.asm import _tool, cubin_asm, dump_asm
from common.inputs import make_inputs
from common.run import _compiled


def selected_cuda_kernel(listing, kernel_name):
    """Keep the profiled function from cuobjdump and nvdisasm's module dumps."""
    ptx = listing["ptx"]
    ptx = ptx[ptx.index(".version "):].split("\nFatbin", 1)[0]
    entries = list(re.finditer(r"(?m)^\.visible \.entry (\S+)\(", ptx))
    symbols = [entry[1] for entry in entries]
    demangled = subprocess.check_output(["c++filt", *symbols], text=True).splitlines()
    position, = [index for index, name in enumerate(demangled) if name == kernel_name]
    selected = entries[position]
    symbol = selected[1]
    files = re.search(r"(?m)^\.file\s+\d+\s", ptx)
    assert files and files.start() > entries[-1].start()
    end = entries[position + 1].start() if position + 1 < len(entries) else files.start()
    file_table = "\n".join(line for line in ptx[files.start():].splitlines() if line.startswith(".file"))
    selected_ptx = ptx[:entries[0].start()] + ptx[selected.start():end] + file_table
    selected_ptx = selected_ptx.replace(str(ROOT) + "/", "")

    target = re.search(r"(?m)^\.target\s+sm_(\d+)(a?)", selected_ptx)
    assert target, "Missing CUDA target in extension PTX"
    native = []
    for binary in re.split(r"(?m)(?=^\s*\.headerflags\b)", listing["sass"]):
        sections = list(re.finditer(r"(?m)^//-+ \.text\.(\S+) -+.*$", binary))
        if not sections:
            continue
        header = binary[:sections[0].start()]
        if not re.search(rf"\bEF_CUDA_SM{target[1]}\b", header):
            continue
        if bool(target[2]) != ("EF_CUDA_ACCELERATORS" in header):
            continue
        for index, section in enumerate(sections):
            if section[1] == symbol:
                end = sections[index + 1].start() if index + 1 < len(sections) else len(binary)
                native.append(header + binary[section.start():end])
    selected_sass, = native
    return {"ptx": selected_ptx, "sass": selected_sass}


def export(rows=4096, cols=4096):
    known = {id(t) for t in gc.get_objects() if type(t) is CachingAutotuner}
    impls = make_implementations()
    profiles = BENCH_DIR / "profiles"
    profiles.mkdir(exist_ok=True)
    x, = make_inputs((rows, cols), dtype=torch.float32)
    expected = softmax_reference(x)
    metadata = {
        "capture_date": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
        "nvcc": _tool("nvcc", "--version").strip(),
        "shape": [rows, cols], "dtype": str(x.dtype),
        "expression": "torch.softmax(x, dim=-1)",
        "tk_source_sha256": hashlib.sha256((BENCH_DIR / "thunderkittens_softmax.cu").read_bytes()).hexdigest(),
        "implementations": {},
    }
    # The default and explicit online paths are identical beyond 16384 columns.
    names_to_profile = ("thunderkittens", "tk_online", "torch_compile") if cols <= 16384 else (
        "thunderkittens", "torch_compile"
    )
    tk_listing = None
    with torch.inference_mode():
        for name in names_to_profile:
            run = impls[name]
            for _ in range(25):
                y = run(x)
            torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)
            assert y.is_contiguous()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    y = run(x)
                torch.cuda.synchronize()
            trace_path = profiles / f"{name}_{rows}x{cols}.json"
            prof.export_chrome_trace(str(trace_path))
            events = [e for e in json.loads(trace_path.read_text())["traceEvents"] if e.get("cat") == "kernel"]
            assert len(events) == 3, (name, "Expected one kernel per call", len(events))
            names = {e["name"] for e in events}
            assert len(names) == 1, names
            record = {"kernel": events[0]["name"], "grid": events[0]["args"]["grid"],
                      "block": events[0]["args"]["block"], "profile_calls": 3,
                      "gpu_kernel_events": len(events), "rtol": 1e-5, "atol": 1e-6,
                      "profiler_registers_per_thread": events[0]["args"]["registers per thread"],
                      "profiler_shared_bytes": events[0]["args"]["shared memory"]}
            if name == "torch_compile":
                # Match the actual selected config, not compile_results[0].
                assembly = {}
                for tuner in gc.get_objects():
                    if type(tuner) is not CachingAutotuner or id(tuner) in known:
                        continue
                    assert len(tuner.launchers) == 1
                    launcher = tuner.launchers[0]
                    matches = [r for r in tuner.compile_results if r.config == launcher.config]
                    assert len(matches) == 1
                    kernel = _compiled[matches[0].kernel.hash]
                    if kernel.name not in names:
                        continue
                    assembly[kernel.name] = cubin_asm(kernel.asm)
                    record.update(config=str(launcher.config), registers=launcher.n_regs,
                                  shared_bytes=kernel.metadata.shared, hash=kernel.hash)
                assert set(assembly) == names, (set(assembly), names)
            else:
                if tk_listing is None:
                    tk_listing, = impls["thunderkittens"].asm().values()
                kernel_name = record["kernel"]
                wide = re.match(r"void softmax_wide_kernel<(\d+)>", kernel_name)
                if wide:
                    filename = f"softmax_wide_tile{wide[1]}"
                else:
                    assert kernel_name.startswith("softmax_online_kernel("), kernel_name
                    filename = "softmax_online_tile256"
                assembly = {filename: selected_cuda_kernel(tk_listing, kernel_name)}
            assert assembly and all(a["ptx"].strip() and a["sass"].strip() for a in assembly.values())
            for listing in assembly.values():
                for kind in ("ptx", "sass"):
                    listing[kind] = "\n".join(line.rstrip() for line in listing[kind].splitlines()).rstrip() + "\n"
            directory = "torch_compile" if name == "torch_compile" else "thunderkittens"
            dump_asm(assembly, BENCH_DIR / "asm" / directory)
            metadata["implementations"][name] = record
    print(json.dumps(metadata, indent=2))
    print("PASS: numerical checks; assembly matched to one GPU kernel per invocation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    args = parser.parse_args()
    export(args.rows, args.cols)
