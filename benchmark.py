"""
benchmark.py — Compare TensorRT FP32 vs FP16 inference latency on Jetson.

Runs N timed iterations of each engine (after warmup) and reports a
latency/throughput table. Use this to quantify the FP16 speedup for
your benchmark results.

Usage (on Jetson):
    python benchmark.py

    # Custom number of runs:
    python benchmark.py --runs 200

Requirements: see requirements_jetson.txt
"""

import argparse
import os

import numpy as np
import pycuda.autoinit          # noqa: F401
import pycuda.driver as cuda
import tensorrt as trt


# ── Engine paths ──────────────────────────────────────────────────────────────
ENGINES = {
    'TensorRT FP32': '/home/jetson/jetson-ppe/best_fp32.engine',
    'TensorRT FP16': '/home/jetson/jetson-ppe/best_fp16.engine',
}

INPUT_SHAPE  = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 14, 8400)


# ── Benchmark one engine ──────────────────────────────────────────────────────
def benchmark(engine_path: str, num_warmup: int = 20, num_runs: int = 100) -> dict:
    logger  = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    input_host  = np.random.rand(*INPUT_SHAPE).astype(np.float32)
    output_host = np.empty(OUTPUT_SHAPE, dtype=np.float32)
    input_dev   = cuda.mem_alloc(input_host.nbytes)
    output_dev  = cuda.mem_alloc(output_host.nbytes)
    stream      = cuda.Stream()

    context.set_tensor_address('images',  int(input_dev))
    context.set_tensor_address('output0', int(output_dev))

    def _run():
        cuda.memcpy_htod_async(input_dev, input_host, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(output_host, output_dev, stream)
        stream.synchronize()

    # Warmup — let the GPU reach steady-state clocks and fill the TRT cache
    for _ in range(num_warmup):
        _run()

    # Timed runs
    import time
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _run()
        latencies.append((time.perf_counter() - t0) * 1000)

    return {
        'mean_ms':  float(np.mean(latencies)),
        'min_ms':   float(np.min(latencies)),
        'max_ms':   float(np.max(latencies)),
        'p50_ms':   float(np.percentile(latencies, 50)),
        'p99_ms':   float(np.percentile(latencies, 99)),
        'fps':      float(1000.0 / np.mean(latencies)),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs',   type=int, default=100,
                        help='Number of timed inference iterations (default 100)')
    parser.add_argument('--warmup', type=int, default=20,
                        help='Number of warmup iterations (default 20)')
    args = parser.parse_args()

    print(f"\nRunning {args.runs} iterations per engine ({args.warmup} warmup)...")
    print(f"Input shape: {INPUT_SHAPE}  (batch=1, RGB, 640×640)\n")

    col = '{:<22} {:>10} {:>10} {:>10} {:>10} {:>8}'
    sep = '─' * 74
    print(col.format('Engine', 'Mean(ms)', 'Min(ms)', 'P50(ms)', 'P99(ms)', 'FPS'))
    print(sep)

    results = {}
    for name, path in ENGINES.items():
        if not os.path.exists(path):
            print(col.format(name, '—', '—', '—', '—', 'NOT FOUND'))
            continue
        r = benchmark(path, num_warmup=args.warmup, num_runs=args.runs)
        results[name] = r
        print(col.format(
            name,
            f"{r['mean_ms']:.2f}",
            f"{r['min_ms']:.2f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
            f"{r['fps']:.1f}",
        ))

    print(sep)

    # Speedup summary
    if len(results) == 2:
        fp32 = results.get('TensorRT FP32')
        fp16 = results.get('TensorRT FP16')
        if fp32 and fp16:
            speedup = fp32['mean_ms'] / fp16['mean_ms']
            print(f"\nFP16 speedup over FP32: {speedup:.2f}x  "
                  f"({fp32['mean_ms']:.2f} ms → {fp16['mean_ms']:.2f} ms)\n")


if __name__ == '__main__':
    main()
