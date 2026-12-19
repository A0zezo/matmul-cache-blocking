# matmul-cache-blocking

Matrix multiplication three ways: a pure-Python triple loop, numpy's dot, and numpy over square tiles. The usual claim is that cache blocking makes multiplication faster; this measures it rather than repeating it, and on top of BLAS the answer is no.

## Layout

```
matmul/kernels.py     naive, plain_dot, blocked
tests/test_kernels.py  6 tests
demo.py                the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
naive vs numpy at 64x64: max difference 7.11e-15

    n  plain dot ms   block 16   block 32   block 64  block 128
  128          0.05       1.28       0.23       0.08       0.06
  256          0.37       9.94       1.92       0.72       0.51
  512          3.08      77.79      15.54       6.24       4.14

block  16 agrees with plain dot: True
block  32 agrees with plain dot: True
block  64 agrees with plain dot: True
block 128 agrees with plain dot: True

naive 32x32:      3.7 ms
naive 48x48:     12.6 ms
naive 64x64:     29.1 ms
```

`python -m pytest -q`:

```
......                                                                   [100%]
6 passed in 0.08s
```

## What the numbers say

- The naive loop agrees with numpy to 7.1e-15, and every block size agrees exactly with plain dot.
- At 512x512: plain dot 3.08 ms, block 128 4.14 ms, block 64 6.24 ms, block 32 15.54 ms, block 16 77.79 ms.
- Hand blocking never wins here. At 512 it is 1.3x slower at the best block size and 25x slower at the worst, because numpy's dot already calls a blocked BLAS kernel and the Python tile loop adds overhead on top of it.
- The naive loop is fine as a reference and useless as a kernel: 3.7 ms at 32x32, 12.6 ms at 48x48, 29.1 ms at 64x64, growing as the cube.

## Limits

- One machine, one BLAS build, median of five runs. Numbers will differ elsewhere, though the ordering will not: plain dot stays ahead.
- The comparison measures Python loop overhead, not cache behaviour. Doing the blocking properly would mean writing the inner kernel too, which is a different project.
- `blocked` still calls BLAS on each tile, so it can only add work to what BLAS already does.
- No threading or BLAS thread-count control, so run-to-run variance is not separated from the blocking effect.
- The naive loop is O(n^3) in Python: beyond 100x100 it is a coffee break, not a benchmark.
