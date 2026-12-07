# Tandem artifact

## Language

**Cost profile** — Hardware measurements that the Tandem searcher uses to predict the cost of candidate plans.

**Transfer service time** — The time the copy engine spends executing a transfer, from the start of device activity to its end.

**Overlap interval** — The time during which a copy-engine transfer and a reduction execute concurrently on the same GPU.

**Coordination cost** — The timing of steps that make work ready, submit it, and communicate its completion between the host and GPUs.

**Execution plan** — A schedule that specifies the transfers, reductions, and synchronization needed to execute a collective.

**Benchmark result** — A measurement from running Tandem or NCCL for a specified collective, message size, and GPU configuration.
