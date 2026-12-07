# Current cost profile

This is the single current dataset used by the offline searcher.

- `ce_transfer/costs.csv`: CE service costs by size and idle/busy state.
- `reduction/costs.csv`: reduction costs by datatype, SM allocation, source count, and size.
- `overlap/costs.csv`: measured CE/reduction overlap and inferred rates per GPU; `status` identifies rows where the model cannot infer positive rates. Rates use normalized progress per microsecond.
- `control/costs.csv`: measured components and assembled paths, selected by `record_type` and `backend` (`gdr` or `host`). All latency fields use microseconds.
- `manifest.json`: GPU and software versions, measurement settings, and table hashes.

Coordination path means are assembled from component means. Component rows retain
sample counts and percentiles; path rows contain means only.

Run `python3 -m profiler` to measure and publish all four tables. Each rank
uses one GPU. Control records the backend available on every rank.
Overlap rates use the transfer and reduction baselines from this run.
