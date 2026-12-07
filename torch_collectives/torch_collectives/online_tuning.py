"""Single-process online tuning for CE communication/compute overlap."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import statistics
import time
from typing import Optional

import torch
import torch.distributed as dist


OVERLAP_CLASSES = (
    "attention_qkv_dgrad",
    "mlp_fc1_dgrad",
    "output_layer_dgrad",
)
_DEFAULT_CANDIDATES = (8, 10, 12, 14, 16, 18, 20, 22, 24)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "no",
    )


def _positive_int(name: str, default: int, *, allow_zero: bool = False) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _default_sm() -> int:
    return _positive_int("DMA_CE_SM_ALLOCATION", 0)


def _candidate_sms() -> tuple[int, ...]:
    raw = os.environ.get("DMA_CE_TUNING_SM_ALLOCATIONS", "").strip()
    if not raw:
        return _DEFAULT_CANDIDATES
    try:
        values = tuple(int(item.strip()) for item in raw.split(","))
    except ValueError as error:
        raise ValueError(
            "DMA_CE_TUNING_SM_ALLOCATIONS must be comma-separated integers"
        ) from error
    if not values or any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise ValueError(
            "DMA_CE_TUNING_SM_ALLOCATIONS must contain unique positive integers"
        )
    return values


def enabled() -> bool:
    return _env_flag("DMA_CE_ONLINE_TUNING")


@dataclass
class _Trial:
    coordinate: str
    sm_allocation: int
    samples_ms: list[float]

    @property
    def median_ms(self) -> float:
        return statistics.median(self.samples_ms)

    def to_dict(self) -> dict[str, object]:
        return {
            "coordinate": self.coordinate,
            "sm_allocation": self.sm_allocation,
            "samples_ms": self.samples_ms,
            "median_ms": self.median_ms,
        }


@dataclass
class _Tuner:
    default_sm: int
    candidates: tuple[int, ...]
    initial_warmups: int
    candidate_warmups: int
    timed_iterations: int
    max_passes: int
    output_path: Optional[Path]
    committed_policy: dict[str, int] = field(default_factory=dict)
    active_policy: dict[str, int] = field(default_factory=dict)
    iteration_records: list[dict[str, object]] = field(default_factory=list)
    trials: list[_Trial] = field(default_factory=list)
    current_iteration: Optional[int] = None
    iteration_start: Optional[float] = None
    iteration_calls: list[dict[str, object]] = field(default_factory=list)
    mode: str = "initial_warmup"
    initial_warmups_done: int = 0
    pass_index: int = 0
    coordinate_index: int = 0
    candidate_index: int = 0
    candidate_iteration: int = 0
    candidate_samples: list[float] = field(default_factory=list)
    pass_changed: bool = False
    tuning_start: Optional[float] = None
    search_start: Optional[float] = None
    tuning_start_iteration: Optional[int] = None
    search_start_iteration: Optional[int] = None
    tuning_complete_iteration: Optional[int] = None
    tuning_wall_time_ms: Optional[float] = None
    search_wall_time_ms: Optional[float] = None

    def __post_init__(self) -> None:
        self.committed_policy = {
            overlap_class: self.default_sm for overlap_class in OVERLAP_CLASSES
        }
        self.active_policy = dict(self.committed_policy)
        if self.initial_warmups == 0:
            self._start_candidate()

    @property
    def complete(self) -> bool:
        return self.mode == "complete"

    @property
    def coordinate(self) -> str:
        return OVERLAP_CLASSES[self.coordinate_index]

    def selected_sm(self, overlap_class: Optional[str]) -> int:
        if overlap_class in self.active_policy:
            return self.active_policy[overlap_class]
        return self.default_sm

    def candidate_sms_for(self, overlap_class: Optional[str]) -> tuple[int, ...]:
        if overlap_class in OVERLAP_CLASSES:
            return self.candidates
        return (self.default_sm,)

    def begin_iteration(self, iteration: int) -> None:
        if self.current_iteration is not None:
            raise RuntimeError("CE tuning iteration already active")
        now = time.perf_counter()
        if self.tuning_start is None:
            self.tuning_start = now
            self.tuning_start_iteration = iteration
        if self.mode == "coordinate" and self.search_start is None:
            self.search_start = now
            self.search_start_iteration = iteration
        self._synchronize_policy()
        torch.cuda.synchronize()
        self.current_iteration = iteration
        self.iteration_calls = []
        self.iteration_start = time.perf_counter()

    def record_call(
        self,
        *,
        overlap_class: Optional[str],
        message_bytes: int,
        datatype: str,
        sm_allocation: int,
        outcome: str,
    ) -> None:
        if self.current_iteration is None:
            return
        self.iteration_calls.append(
            {
                "overlap_class": overlap_class or "non_overlap",
                "message_bytes": message_bytes,
                "datatype": datatype,
                "sm_allocation": sm_allocation,
                "outcome": outcome,
            }
        )

    def end_iteration(self, iteration: int) -> None:
        if self.current_iteration != iteration or self.iteration_start is None:
            raise RuntimeError(
                f"CE tuning iteration mismatch: active={self.current_iteration}, end={iteration}"
            )
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - self.iteration_start) * 1000.0
        elapsed_ms = self._maximum_rank_time(elapsed_ms)
        record = {
            "iteration": iteration,
            "mode": self.mode,
            "pass": self.pass_index,
            "policy": dict(self.active_policy),
            "latency_ms": elapsed_ms,
            "allreduces": self._aggregate_calls(),
        }
        self.iteration_records.append(record)
        self.current_iteration = None
        self.iteration_start = None
        self.iteration_calls = []

        if self.mode == "initial_warmup":
            self.initial_warmups_done += 1
            if self.initial_warmups_done >= self.initial_warmups:
                self._start_candidate()
        elif self.mode == "coordinate":
            if self.candidate_iteration >= self.candidate_warmups:
                self.candidate_samples.append(elapsed_ms)
            self.candidate_iteration += 1
            if self.candidate_iteration >= (
                self.candidate_warmups + self.timed_iterations
            ):
                self._finish_candidate()
        if self.complete and self.tuning_complete_iteration is None:
            completed_at = time.perf_counter()
            self.tuning_complete_iteration = iteration
            assert self.tuning_start is not None
            assert self.search_start is not None
            self.tuning_wall_time_ms = (
                completed_at - self.tuning_start
            ) * 1000.0
            self.search_wall_time_ms = (
                completed_at - self.search_start
            ) * 1000.0
        self._write_output()

    def _start_candidate(self) -> None:
        self.mode = "coordinate"
        self.candidate_iteration = 0
        self.candidate_samples = []
        self.active_policy = dict(self.committed_policy)
        self.active_policy[self.coordinate] = self.candidates[self.candidate_index]

    def _finish_candidate(self) -> None:
        self.trials.append(
            _Trial(
                coordinate=self.coordinate,
                sm_allocation=self.candidates[self.candidate_index],
                samples_ms=list(self.candidate_samples),
            )
        )
        self.candidate_index += 1
        if self.candidate_index < len(self.candidates):
            self._start_candidate()
            return

        # The final candidate-count trials are exactly the just-completed
        # coordinate sweep, including repeated coordinates from earlier passes.
        coordinate_trials = self.trials[-len(self.candidates) :]
        winner = min(
            coordinate_trials,
            key=lambda trial: (trial.median_ms, trial.sm_allocation),
        )
        previous = self.committed_policy[self.coordinate]
        self.committed_policy[self.coordinate] = winner.sm_allocation
        self.pass_changed = self.pass_changed or previous != winner.sm_allocation

        self.coordinate_index += 1
        self.candidate_index = 0
        if self.coordinate_index < len(OVERLAP_CLASSES):
            self._start_candidate()
            return

        self.pass_index += 1
        if self.pass_index >= self.max_passes or not self.pass_changed:
            self.mode = "complete"
            self.active_policy = dict(self.committed_policy)
            return
        self.coordinate_index = 0
        self.pass_changed = False
        self._start_candidate()

    def _aggregate_calls(self) -> list[dict[str, object]]:
        counts: dict[tuple[object, ...], int] = {}
        for call in self.iteration_calls:
            key = (
                call["overlap_class"],
                call["message_bytes"],
                call["datatype"],
                call["sm_allocation"],
                call["outcome"],
            )
            counts[key] = counts.get(key, 0) + 1
        return [
            {
                "overlap_class": key[0],
                "message_bytes": key[1],
                "datatype": key[2],
                "sm_allocation": key[3],
                "outcome": key[4],
                "count": count,
            }
            for key, count in sorted(counts.items(), key=lambda item: str(item[0]))
        ]

    def _maximum_rank_time(self, elapsed_ms: float) -> float:
        if not dist.is_available() or not dist.is_initialized():
            return elapsed_ms
        value = torch.tensor(
            elapsed_ms,
            dtype=torch.float64,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return float(value.item())

    def _synchronize_policy(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return
        values = [
            self.active_policy[overlap_class] for overlap_class in OVERLAP_CLASSES
        ]
        tensor = torch.tensor(
            values,
            dtype=torch.int32,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        dist.broadcast(tensor, src=0)
        synchronized = [int(value) for value in tensor.cpu().tolist()]
        self.active_policy = dict(zip(OVERLAP_CLASSES, synchronized))

    def _write_output(self) -> None:
        if self.output_path is None:
            return
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
        tuning_records = self.iteration_records
        search_records = [
            record
            for record in self.iteration_records
            if record["mode"] == "coordinate"
        ]
        document = {
            "format": "ce-online-tuning-v1",
            "status": "complete" if self.complete else "running",
            "candidates": list(self.candidates),
            "initial_warmups": self.initial_warmups,
            "candidate_warmups": self.candidate_warmups,
            "timed_iterations": self.timed_iterations,
            "max_passes": self.max_passes,
            "default_sm": self.default_sm,
            "best_policy": dict(self.committed_policy),
            "active_policy": dict(self.active_policy),
            "tuning_start_iteration": self.tuning_start_iteration,
            "tuning_complete_iteration": self.tuning_complete_iteration,
            "tuning_iterations": len(tuning_records),
            "tuning_iteration_latency_ms": sum(
                float(record["latency_ms"]) for record in tuning_records
            ),
            "tuning_wall_time_ms": self.tuning_wall_time_ms,
            "search_start_iteration": self.search_start_iteration,
            "search_iterations": len(search_records),
            "search_iteration_latency_ms": sum(
                float(record["latency_ms"]) for record in search_records
            ),
            "search_wall_time_ms": self.search_wall_time_ms,
            "trials": [trial.to_dict() for trial in self.trials],
            "iterations": self.iteration_records,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.output_path)


_TUNER: Optional[_Tuner] = None


def _configured_tuner() -> Optional[_Tuner]:
    global _TUNER
    if not enabled():
        return None
    if _TUNER is None:
        raw_output = os.environ.get("DMA_CE_TUNING_OUTPUT", "").strip()
        _TUNER = _Tuner(
            default_sm=_default_sm(),
            candidates=_candidate_sms(),
            initial_warmups=_positive_int(
                "DMA_CE_TUNING_INITIAL_WARMUPS", 3, allow_zero=True
            ),
            candidate_warmups=_positive_int(
                "DMA_CE_TUNING_CANDIDATE_WARMUPS", 1, allow_zero=True
            ),
            timed_iterations=_positive_int("DMA_CE_TUNING_ITERATIONS", 3),
            max_passes=_positive_int("DMA_CE_TUNING_PASSES", 1),
            output_path=Path(raw_output).resolve() if raw_output else None,
        )
    return _TUNER


def selected_sm(overlap_class: Optional[str]) -> int:
    tuner = _configured_tuner()
    return _default_sm() if tuner is None else tuner.selected_sm(overlap_class)


def candidate_sms(overlap_class: Optional[str]) -> tuple[int, ...]:
    tuner = _configured_tuner()
    return (_default_sm(),) if tuner is None else tuner.candidate_sms_for(overlap_class)


def begin_iteration(iteration: int) -> None:
    tuner = _configured_tuner()
    if tuner is not None and not tuner.complete:
        tuner.begin_iteration(iteration)


def end_iteration(iteration: int) -> None:
    tuner = _configured_tuner()
    if tuner is not None and tuner.current_iteration is not None:
        tuner.end_iteration(iteration)


def record_all_reduce(
    *,
    overlap_class: Optional[str],
    message_bytes: int,
    datatype: str,
    sm_allocation: int,
    outcome: str,
) -> None:
    tuner = _configured_tuner()
    if tuner is not None:
        tuner.record_call(
            overlap_class=overlap_class,
            message_bytes=message_bytes,
            datatype=datatype,
            sm_allocation=sm_allocation,
            outcome=outcome,
        )
