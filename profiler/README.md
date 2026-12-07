# Cost profiler

From a configured A800 build, run `python3 -m profiler` with two GPUs visible.
The command builds `tandem_profiler`, runs all four measurements, and publishes the
validated tables in `artifacts/cost_profile/`. Use `--profile-root` to select
a different dataset. The full profile covers the primitive sizes and reduction source counts for the two-, four-, and eight-rank paper grids. All measurements use the same two GPUs. Use `python3 -m profiler --quick-check` for the two-rank, 1 MiB search.

| Native mode | Ranks | Measurement |
| --- | ---: | --- |
| transfer | 2 | Bidirectional peer-copy service time from CUPTI, with idle and busy copy engines |
| reduction | 1 | Incremental local reduction cost from paired CUPTI kernel durations, median((T4 − T2) / 2) |
| overlap | 2 | Peer-copy and local reduction intervals on both GPUs, combined with the standalone baselines |
| control | 2 | CPU/GPU counter visibility, copy submission and completion, and host notification |

Each rank operates one GPU. Reduction and overlap prepare executor steps in memory.
In busy measurements a 64 MiB copy precedes the target on the same stream.
Overlap and control read NVIDIA driver clock samples to convert device timestamps
to the host clock. These modes need access to the GPUs and `/dev/nvidiactl`.

Control tries a GDRCopy allocation on every participating rank. If each rank
can open, pin and map it, the profiler uses GDRCopy. Otherwise it uses mapped
host memory throughout. The manifest identifies the participating GPUs, CUDA and driver versions,
coordination backend, measurement settings, and hashes of the four tables.
Overlap also records the transfer and reduction baseline hashes used to infer its rates. A failed collection preserves the previous
profile.

## How Python produces the profile

`python3 -m profiler` is the reviewer entry point. Follow `_collect()` in
`cli.py` for the launch order. Each mode produces the table consumed by search
before the next mode starts.

| Measurement | Python's responsibility | Output |
| --- | --- | --- |
| Transfer | The CLI starts the native sweep. The native mode writes the table directly. | `ce_transfer/costs.csv` |
| Reduction | `reduction.py` enumerates the sweep, checks every requested coordinate, and saves the native paired T2/T4 estimates. | `reduction/costs.csv` |
| Control | `control.py` validates counter placement, summarizes observations by rank, and composes coordination path costs. | `control/costs.csv` |
| Overlap | `overlap.py` combines concurrent timestamps with the transfer and reduction tables from this run to infer progress rates. | `overlap/costs.csv` |

`profile.py` records hardware and software provenance, writes the manifest
with table checksums, and loads the profile through the searcher's own loader.
Only a successful run replaces the published directory. Launch manifests and
raw samples stay in the temporary workspace.
