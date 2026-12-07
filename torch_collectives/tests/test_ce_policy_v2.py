from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from torch_collectives.ce_policy import (
    CePlanCatalog,
    configured_sm_allocation,
)


class CePolicyV2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        plan = root / "plan.json"
        plan.write_text(
            json.dumps(
                {
                    "format": "ce-connection-v2",
                    "collective": "allreduce",
                    "buffer_aliasing": "exact",
                    "num_blocks": 8,
                    "message_size_constraints": {
                        "min_bytes": 1 << 20,
                        "max_bytes": 4 << 20,
                        "multiple_of": 64,
                    },
                }
            ),
            encoding="utf-8",
        )
        plan10 = root / "plan10.json"
        plan10.write_text(
            plan.read_text(encoding="utf-8").replace(
                '"num_blocks": 8', '"num_blocks": 10'
            ),
            encoding="utf-8",
        )
        self.catalog_path = root / "catalog.json"
        self.catalog_path.write_text(
            json.dumps(
                {
                    "format": "ce-plan-catalog-v2",
                    "executor_resources": {
                        "fifo_slot_bytes": 64 << 20,
                        "scratch_bytes": 2 << 20,
                    },
                    "entries": [
                        {
                            "nranks": 4,
                            "collective": "allreduce",
                            "datatype": "bfloat16",
                            "buffer_aliasing": "exact",
                            "sm_allocation": 8,
                            "buckets": [
                                {
                                    "max_message_bytes": 4 << 20,
                                    "plan": "plan.json",
                                    "measured_latency_us": 12.0,
                                }
                            ],
                        },
                        {
                            "nranks": 4,
                            "collective": "allreduce",
                            "datatype": "bfloat16",
                            "buffer_aliasing": "exact",
                            "sm_allocation": 10,
                            "buckets": [
                                {
                                    "max_message_bytes": 4 << 20,
                                    "plan": "plan10.json",
                                    "measured_latency_us": 10.0,
                                }
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_bfloat16_frontier_is_cross_datatype_fallback(self) -> None:
        catalog = CePlanCatalog(self.catalog_path)
        exact = catalog.lookup(
            "allreduce", 4, 2 << 20, "bfloat16", "exact", 8
        )
        reused = catalog.lookup(
            "allreduce", 4, 2 << 20, "float32", "exact", 8
        )
        self.assertEqual(exact.plan_path, reused.plan_path)
        self.assertEqual(reused.profiled_datatype, "bfloat16")
        self.assertEqual(catalog.resources.fifo_slot_bytes, 64 << 20)
        fastest = catalog.lookup_lowest_latency(
            "allreduce", 4, 2 << 20, "bfloat16", "exact"
        )
        self.assertEqual(fastest.sm_allocation, 10)

    def test_requires_explicit_sm_allocation(self) -> None:
        previous = os.environ.pop("DMA_CE_SM_ALLOCATION", None)
        try:
            with self.assertRaises(ValueError):
                configured_sm_allocation()
            os.environ["DMA_CE_SM_ALLOCATION"] = "8"
            self.assertEqual(configured_sm_allocation(), 8)
        finally:
            os.environ.pop("DMA_CE_SM_ALLOCATION", None)
            if previous is not None:
                os.environ["DMA_CE_SM_ALLOCATION"] = previous


if __name__ == "__main__":
    unittest.main()
