# Qwen2.5-0.5B v_proj optical short benchmark

Date: 2026-12-11. Target: layer-0 `self_attn.v_proj.weight`, shape
`[128, 896]` (`[out, in]`), from the real Qwen2.5-0.5B-Instruct checkpoint.

## Environment

- Machine: Panasonic CFSV7-3L, Intel Core i5-8250U (4 cores / 8 threads),
  8 GB RAM, Windows 10 19045.
- Lumerical: 2025 R2, build 4175, `interconnect.exe` 9.16.4175.
- License: `ANSYSLMD_LICENSE_FILE=1055@localhost`; license server UP and
  `interconnect.exe -server` launched and completed ONA solves.
- Python: project `.venv`, Python 3.13.0, NumPy 2.4.1; Lumerical Python
  3.13.1 / `lumapi.py`.
- Full machine/license record: `environment.json`.

## Real weight source

HuggingFace is blocked on this machine, but ModelScope's file API is
reachable. I fetched only the safetensors byte range for:

```text
model.layers.0.self_attn.v_proj.weight
```

The full safetensors file is 988,097,824 bytes; the tensor payload is 229,376
bytes, BF16, shape `[128,896]`, weight standard deviation 0.011472. It was
converted to float64 and stored in `v_proj_layer0.npz`. The 988 MB checkpoint
was not downloaded. See `weight_provenance.json`.

## ONA configuration

Both sizes use the existing project testbench:

```text
Optical Network Analyzer, scattering data
193.09–193.11 THz, 3 frequency points
minimum amplitude 1e-30, minimum loss 300 dB, sensitivity -300 dB
```

One source port is excited at a time; all output transmissions are read from
the ONA. This is frequency-domain, not the older time-domain MNIST 46.51 s /
45.39 s record.

## 16x16 short run

One real top-left `16x16` block was used; 4 dispersed ports `0, 5, 10, 15`.

| item | measured |
|---|---:|
| weight compile (SVD/Clements) | 0.008 s |
| INTERCONNECT `add_svd` + ONA + connections | 28.740 s |
| process/app creation | 3.828 s |
| first port wall / solve / read | 5.279 / 5.204 / 0.042 s |
| other 3 ports wall | 7.397, 8.014, 7.074 s |
| mean 4-port wall | 6.941 s |
| peak process-tree RSS | 711.5 MiB |
| MZI count | 240 total (120 + 120) |
| primitive elements | 1,456 |

Matrix check `H[:,j]` against `W[:,j] / recovery_scale`:

| port | relative error | max absolute error |
|---:|---:|---:|
| 0 | 4.228e-15 | 1.524e-16 |
| 5 | 4.904e-15 | 8.463e-17 |
| 10 | 4.138e-15 | 9.102e-17 |
| 15 | 5.037e-15 | 7.208e-17 |

The four columns are saved in `benchmark/partial_H_16.npz`; raw timings and
log are `benchmark/short_16.json` and `benchmark/short_16.log`.

### 16x16 topology reuse

Second real `16x16` block at rows/columns `[32:48, 32:48]`, same circuit,
only phase shifters and attenuators updated:

- compile: 0.0079 s
- parameter update: 4.571 s (1,008 parameter writes)
- verification port 10: wall 6.554 s, solve 6.460 s

Reuse check against the second block:

```text
relative error    4.421e-15
max absolute      5.042e-17
```

So topology reuse works; the connection graph is not rebuilt.

## 64x64 short run: timeout

The `64x64` real block has 4,032 MZI and 24,192 primitive elements. On this
8 GB laptop, the `add_svd` build had not returned after **2,804 s (46 min 44 s)**;
no port solve started. I stopped it and preserved:

- `benchmark/short_64.log`
- `benchmark/short_64.json` (`status: timeout`, `stage_reached: build_svd`)

Observed peak working set during the build: about 748 MB. There is **no measured
64 H column and no measured 64 single-port time**; do not present a 64
extrapolation as measured.

The 64 build alone, if every one of the 28 blocks needed a rebuild, would be at
least:

```text
28 × 46.74 min ≈ 1,309 min ≈ 21.8 h
```

That lower bound already exceeds the entire 16x16 layer estimate below, even
before any 64 port solve is counted. The 64 path is therefore not practical for
a full extraction on this machine in its current build implementation.

## Short-run comparison

| item | 16x16 | 64x64 |
|---|---:|---:|
| real block | top-left 16x16 | top-left 64x64 |
| MZI per block | 240 | 4,032 |
| primitive elements | 1,456 | 24,192 |
| weight compile | 0.008 s | 0.157 s |
| INTERCONNECT build | **28.740 s** | **>2,800 s (timeout)** |
| first port wall | 5.279 s | **not reached** |
| measured port mean | 6.941 s | **not measured** |
| single block full extraction | 139.804 s (est.) | **not measured** |
| full-layer solves | 7,168 | 1,792 |
| full-layer rebuild | 17.40 h (est.) | **>21.8 h build-only lower bound** |
| full-layer reuse | 14.40 h (est.) | **not measured** |

The 64 build was stopped after 2,804 s (46 min 44 s) with no port solve. The
21.8 h figure is only `28 × 46.74 min`; it excludes ONA solves and updates, so
it is a lower bound, not a 64-layer estimate.

## Estimates from the 16x16 measurements

Let:

```text
P16 = 6.941 s       mean measured port wall
B16 = 28.740 s      build
C16 = 0.008 s       compile
U16 = 4.571 s       phase/attenuator update
n16 = 16            ports per block
N16 = 448           blocks (8 × 56)
```

```text
block_full_16 = C16 + B16 + n16*P16 = 139.804 s
block_reuse_16 = C16 + U16 + n16*P16 = 115.635 s

layer_rebuild_16 = 448 × 139.804 s = 62,632 s = 17.40 h
layer_reuse_16  = 448*C16 + B16 + 447*U16 + 448*16*P16
                = 51,829 s = 14.40 h
```

The 64 layer estimate is intentionally omitted because no 64 port or solve
measurement exists. The timeout lower bound above is sufficient to rule it out
as the faster choice on this machine.

## Recommendation

On this i5-8250U / 8 GB machine, **choose 16x16** for the full v_proj
extraction. It has more solves (7,168) but each circuit is only 240 MZI and
already demonstrates ~4e-15 column accuracy. The 64x64 circuit has only 1,792
solves, but its 4,032-MZI build alone exceeded 46 minutes per block.

If 64x64 is required, first fix the build path (bulk/compiled circuit creation or
a prebuilt `.icp`), then rerun the same 4-port short test; do not extrapolate
from the current timeout.

## Full extraction commands

Block checkpoints, complex H, recovery scale and coordinates:

```powershell
.\.venv\Scripts\python.exe lumerical\qwen_vproj_full.py --size 16 --resume
# optional and currently impractical on this machine:
.\.venv\Scripts\python.exe lumerical\qwen_vproj_full.py --size 64 --resume
```

Each completed block is written under
`progress/10_qwen_vproj/full/size_16/blocks/` and the manifest is updated after
each block. The command was smoke-tested with `--limit 1` into
`full_test2/size_16`: block `(0,0)` was saved with all 16 columns,
`recovery_scale=1.0`, relative error `5.331e-15`, solve time `105.207 s`, and
the manifest was resumable.

Assembly:

```powershell
.\.venv\Scripts\python.exe lumerical\qwen_vproj_assemble.py --size 16
```

Optional Qwen end-to-end check (requires full local model + torch/transformers;
not installed here):

```powershell
.\.venv\Scripts\python.exe lumerical\qwen_vproj_qwen_check.py `
  --model D:\Qwen2.5-0.5B-Instruct `
  --assembled progress\10_qwen_vproj\assembled\v_proj_assembled.npz
```
