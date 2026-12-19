"""Time plain BLAS against hand-written cache blocking, and check the naive loop."""
import statistics
import time

import numpy as np

from matmul import blocked, naive, plain_dot

rng = np.random.default_rng(0)
small = rng.normal(size=(64, 64))
print(f"naive vs numpy at 64x64: max difference {np.abs(naive(small, small) - plain_dot(small, small)).max():.2e}")

def timeit(function, *args, repeats=5):
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)

print()
print(f"{'n':>5} {'plain dot ms':>13} {'block 16':>10} {'block 32':>10} {'block 64':>10} {'block 128':>10}")
for n in (128, 256, 512):
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    plain = timeit(plain_dot, a, b)
    row = [timeit(blocked, a, b, size) for size in (16, 32, 64, 128)]
    print(f"{n:5d} {plain:13.2f} " + " ".join(f"{value:10.2f}" for value in row))

print()
a = rng.normal(size=(256, 256))
b = rng.normal(size=(256, 256))
reference = plain_dot(a, b)
for size in (16, 32, 64, 128):
    print(f"block {size:3d} agrees with plain dot: {np.allclose(blocked(a, b, size), reference)}")

print()
for n in (32, 48, 64):
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    start = time.perf_counter()
    naive(a, b)
    elapsed = (time.perf_counter() - start) * 1000
    print(f"naive {n}x{n}: {elapsed:8.1f} ms")
