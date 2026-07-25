# Per-device profiles

One JSON per distinct GPU, keyed `<architecture>-<gpu_cores>core` (e.g.
`applegpu_g17g-10core.json`). Holds only the EXPENSIVE, MEASURED
ceilings — everything cheap (RAM, wired limit, OS wired) is probed live
by `harness/device.py` and must not be stored here.

Required fields:

| field | meaning | source |
|---|---|---|
| `peak_bw_gbs` | sustained GPU read bandwidth, large working set | `census/bandwidth.py`, `bw_read` @1024MB |
| `sustained_bw_gbs` | 20-min soak figure (throttle-checked) | `census/throttle.py` |
| `peak_tflops_fp16` | matmul ceiling, fp16 Neural-Accelerator path | `census/matmul_ceiling.py` |
| `peak_tflops_int8` | matmul ceiling, i8xi8->i32 NA path | `census/na_probe.py` |
| `measured_on` | ISO date | — |
| `notes` | anything that qualifies the numbers | — |

Do NOT copy another device's file as a starting point. A wrong ceiling
silently rescales every `%roofline` number in the repo, which is the
exact class of error this directory exists to prevent.
