import torch

import torch_collectives
from sglang.srt.distributed import experimental_collectives


class _Tensor:
    device = torch.device("cuda", 0)


def test_explicit_collective_phases(monkeypatch):
    calls = []
    synchronizations = []

    monkeypatch.setenv("DMA_COLLECTIVE_BACKEND", "mscclpp")
    monkeypatch.setenv("DMA_COLLECTIVE_SWITCH_AFTER_WARMUP", "1")
    monkeypatch.setattr(experimental_collectives, "_phase", "default")
    monkeypatch.setattr(experimental_collectives, "_phase_transitions", 0)
    monkeypatch.setattr(experimental_collectives, "_warmup_synchronizations", 0)
    monkeypatch.setattr(
        torch_collectives,
        "all_reduce",
        lambda tensor, *, group: calls.append((tensor, group)),
    )
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device: synchronizations.append(device),
    )

    assert experimental_collectives.switch_after_warmup_enabled()
    assert experimental_collectives.phase() == "default"
    assert not experimental_collectives.enabled()

    assert experimental_collectives.set_phase("warmup") == (
        "default",
        "warmup",
    )
    assert experimental_collectives.enabled()
    experimental_collectives.all_reduce(_Tensor(), "tp-group")
    assert len(calls) == 1
    assert synchronizations == [torch.device("cuda", 0)]

    assert experimental_collectives.set_phase("async") == ("warmup", "async")
    experimental_collectives.all_reduce(_Tensor(), "tp-group")
    assert len(calls) == 2
    assert len(synchronizations) == 1

    stats = experimental_collectives.stats()
    assert stats["sglang.phase_transitions"] == 2
    assert stats["sglang.warmup_synchronizations"] == 1
