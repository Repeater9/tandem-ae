from __future__ import annotations

from itertools import product
import unittest

from orchestrator.costs import SyntheticCostModel
from orchestrator.pipeline import BufferKind
from orchestrator.schema import OpKind
from orchestrator.reduction_grouping import (
    optimize_scalar_finish_grouping,
)
from orchestrator.artifacts.plan import (
    bind_resource_requirements,
    pipeline_to_plan_dict,
)
from orchestrator.templates.executable import (
    DirectReplicateReduceConfig,
    DirectReplicateReduceStructuralConfig,
    PairwiseRsConfig,
    PairwiseRsStructuralConfig,
    RecursiveExchangeConfig,
    RingRsPairwiseAgConfig,
    RingRsRecursiveDoublingAgConfig,
    RingRsRingAgConfig,
    build_direct_replicate_reduce,
    build_pairwise_reduce_scatter,
    build_pairwise_rs_pairwise_ag,
    build_pairwise_rs_recursive_doubling_ag,
    build_pairwise_rs_ring_ag,
    build_recursive_exchange,
    build_ring_rs_pairwise_ag,
    build_ring_rs_recursive_doubling_ag,
    build_ring_rs_ring_ag,
    optimize_direct_replicate_reduce,
    optimize_pairwise_rs_grouping,
)
from orchestrator.simulation import simulate
from orchestrator.explorer import (
    build_direct_replicate_candidate,
    build_pairwise_rs_candidate,
    build_ring_rs_pairwise_ag_candidate,
    build_ring_rs_recursive_doubling_ag_candidate,
    build_ring_rs_ring_ag_candidate,
)


def _timing_graph(schedule, message_bytes):
    return simulate(
        schedule, message_bytes, SyntheticCostModel()
    ).graph


def _compositions(total: int) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = []

    def visit(remaining: int, prefix: tuple[int, ...]) -> None:
        if remaining == 0:
            result.append(prefix)
            return
        for value in range(1, remaining + 1):
            visit(remaining - value, prefix + (value,))

    visit(total, ())
    return tuple(result)


class ReductionGroupingDpTest(unittest.TestCase):
    def test_matches_exhaustive_oracle_and_returns_one_optimum(self) -> None:
        arrivals = (
            (2.0, 5.0, 8.0),
            (4.0, 6.0, 12.0),
        )

        def transition(
            finish: float,
            *,
            chunk: int,
            consumed: int,
            group_size: int,
            final_group: bool,
        ) -> float:
            del final_group
            ready = arrivals[chunk][consumed + group_size - 1]
            reduction = {1: 2.2, 2: 3.0, 3: 4.4}[group_size]
            return max(finish, ready) + reduction

        optimized = optimize_scalar_finish_grouping(
            chunk_count=2,
            contributions_per_chunk=3,
            initial_finish_us=1.0,
            transition=transition,
        )

        exhaustive: list[tuple[float, tuple[tuple[int, ...], ...]]] = []
        choices = _compositions(3)
        for grouping in product(choices, repeat=2):
            finish = 1.0
            for chunk, groups in enumerate(grouping):
                consumed = 0
                for group_index, group_size in enumerate(groups):
                    finish = transition(
                        finish,
                        chunk=chunk,
                        consumed=consumed,
                        group_size=group_size,
                        final_group=group_index == len(groups) - 1,
                    )
                    consumed += group_size
            exhaustive.append((finish, grouping))
        expected = min(exhaustive)
        self.assertEqual(
            (optimized.final_state, optimized.groups),
            expected,
        )


class DirectReplicateV2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = build_direct_replicate_reduce(
            nranks=4,
            config=DirectReplicateReduceConfig(
                chunk_count=2,
                reduction_groups=((1, 2), (3,)),
                sm_allocation=24,
            ),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )

    def test_transfer_ownership_and_chunk_major_proxy_order(self) -> None:
        self.assertEqual(len(self.schedule.transfers), 4 * 2 * 3)
        rank0 = self.schedule.rank_map[0]
        self.assertEqual(
            rank0.proxy_transfers,
            (
                "direct.c0.p1.r0_to_r1",
                "direct.c0.p2.r0_to_r2",
                "direct.c0.p3.r0_to_r3",
                "direct.c1.p1.r0_to_r1",
                "direct.c1.p2.r0_to_r2",
                "direct.c1.p3.r0_to_r3",
            ),
        )
        published = tuple(
            transfer_id
            for step in rank0.gpu_steps
            for transfer_id in step.publish
        )
        self.assertEqual(published, rank0.proxy_transfers)

    def test_v2_json_contains_executable_semantics_only(self) -> None:
        document = pipeline_to_plan_dict(self.schedule)
        self.assertEqual(document["format"], "ce-connection-v2")
        self.assertNotIn("slot_bytes", document)
        serialized = repr(document)
        self.assertNotIn("sender_published", serialized)
        self.assertNotIn("recv_completed", serialized)
        self.assertEqual(
            document["message_size_constraints"],
            {
                "min_bytes": 1 << 20,
                "max_bytes": 16 << 20,
                "multiple_of": 32,
            },
        )

    def test_concrete_resource_binding(self) -> None:
        requirements = bind_resource_requirements(
            self.schedule, 16 << 20
        )
        self.assertEqual(requirements.fifo_slot_bytes, 8 << 20)
        self.assertEqual(requirements.scratch_bytes, 0)
        self.assertTrue(
            all(
                transfer.destination.kind is BufferKind.RECV_FIFO
                for transfer in self.schedule.transfers
            )
        )

    def test_simulator_dag_derives_cross_rank_lifecycle(self) -> None:
        graph = _timing_graph(self.schedule, 16 << 20)
        transfer_id = "direct.c0.p1.r0_to_r1"
        operations = graph.operation_map
        self.assertIn(f"{transfer_id}.sender_published", operations)
        self.assertIn(f"{transfer_id}.send_completed", operations)
        self.assertIn(f"{transfer_id}.recv_completed", operations)
        self.assertIn(
            "rank0.entry_publish.exit",
            operations[f"{transfer_id}.issue"].deps,
        )
        receiver_step = operations["rank1.chunk0.group0.entry"]
        self.assertIn(f"{transfer_id}.recv_completed", receiver_step.deps)

    def test_inplace_uses_one_chunk_scratch_and_identity_waits(self) -> None:
        schedule = build_direct_replicate_reduce(
            nranks=4,
            config=DirectReplicateReduceConfig(
                chunk_count=2,
                reduction_groups=((1, 2), (1, 2)),
                sm_allocation=24,
                inplace=True,
            ),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        rank0 = schedule.rank_map[0]
        final_steps = tuple(
            step
            for step in rank0.gpu_steps
            if step.wait_send_completed
        )
        self.assertEqual(
            tuple(step.wait_send_completed for step in final_steps),
            (
                ("direct.c0.p3.r0_to_r3",),
                ("direct.c1.p3.r0_to_r3",),
            ),
        )
        first_intermediate = rank0.gpu_steps[1].operations[0]
        self.assertEqual(
            first_intermediate.destinations[0].kind,
            BufferKind.SCRATCH,
        )
        requirements = bind_resource_requirements(schedule, 16 << 20)
        self.assertEqual(requirements.scratch_bytes, 8 << 20)
        graph = _timing_graph(schedule, 16 << 20)
        self.assertIn(
            "direct.c0.p3.r0_to_r3.send_completed",
            graph.operation_map["rank0.chunk0.group1.entry"].deps,
        )

    def test_template_returns_one_dp_optimized_grouping(self) -> None:
        class Cost:
            def transfer_issue_cost_us(self, size_bytes, **kwargs):
                return 0.0

            def transfer_event_cost_us(self, size_bytes, **kwargs):
                return 0.0

            def transfer_us(self, size_bytes, **kwargs):
                return 1.0

            def transfer_sender_publish_us(self, size_bytes):
                return 0.0

            def transfer_recv_completion_us(self, size_bytes, **kwargs):
                return 0.0

            def reduction_setup_us(self, sm_allocation, **kwargs):
                return 0.0

            def reduction_us(
                self, size_bytes, *, sources, sm_allocation, **kwargs
            ):
                # One 4-source reduction is cheaper than three 2-source
                # reductions after all three contributions have arrived.
                return {2: 10.0, 3: 8.0, 4: 3.0}[sources]

        config = optimize_direct_replicate_reduce(
            nranks=4,
            representative_message_bytes=16 << 20,
            structural=DirectReplicateReduceStructuralConfig(
                chunk_count=2,
                sm_allocation=24,
            ),
            cost_model=Cost(),
        )
        self.assertIsInstance(config, DirectReplicateReduceConfig)
        self.assertEqual(config.reduction_groups, ((3,), (3,)))

    def test_end_to_end_candidate_uses_one_schedule_source(self) -> None:
        class Cost:
            def transfer_issue_cost_us(self, size_bytes, **kwargs):
                return 0.1

            def transfer_event_cost_us(self, size_bytes, **kwargs):
                return 0.1

            def transfer_us(self, size_bytes, **kwargs):
                return 1.0

            def transfer_sender_publish_us(self, size_bytes):
                return 0.2

            def transfer_sender_completion_us(self, size_bytes):
                return 0.3

            def transfer_sender_observation_after_publish_us(self, size_bytes):
                return 0.1

            def transfer_recv_completion_us(self, size_bytes, **kwargs):
                return 0.4

            def reduction_setup_us(self, sm_allocation, **kwargs):
                return 0.5

            def reduction_us(
                self, size_bytes, *, sources, sm_allocation, **kwargs
            ):
                return float(sources)

            def cost_us(self, operation, sm_allocation):
                if operation.kind is OpKind.TRANSFER:
                    return 1.0
                if operation.kind is OpKind.REDUCTION:
                    return float(operation.sources)
                kind = operation.metadata.get("control_kind")
                return {
                    "transfer_issue": 0.1,
                    "transfer_event": 0.1,
                    "transfer_sender_published": 0.2,
                    "transfer_send_completed": 0.1,
                    "transfer_recv_completed": 0.4,
                    "reduction_setup": 0.5,
                }.get(kind, 0.0)

        candidate = build_direct_replicate_candidate(
            nranks=4,
            representative_message_bytes=16 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            cost_model=Cost(),
        )
        self.assertGreater(candidate.latency_us, 0.0)
        self.assertEqual(
            candidate.plan["format"], "ce-connection-v2"
        )
        self.assertEqual(
            candidate.simulation.graph.metadata["v2_executable_schedule"],
            True,
        )
        inplace = build_direct_replicate_candidate(
            nranks=4,
            representative_message_bytes=16 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            cost_model=Cost(),
            inplace=True,
        )
        self.assertEqual(
            inplace.plan["buffer_aliasing"], "exact"
        )
        self.assertGreater(
            bind_resource_requirements(
                inplace.pipeline, 16 << 20
            ).scratch_bytes,
            0,
        )


class RecursiveExchangeV2Test(unittest.TestCase):
    def test_stage_major_program_and_resource_requirements(self) -> None:
        schedule = build_recursive_exchange(
            nranks=4,
            config=RecursiveExchangeConfig(
                chunk_count=2,
                sm_allocation=24,
            ),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        rank0 = schedule.rank_map[0]
        self.assertEqual(
            rank0.proxy_transfers,
            (
                "recursive.s0.c0.r0_to_r1",
                "recursive.s0.c1.r0_to_r1",
                "recursive.s1.c0.r0_to_r2",
                "recursive.s1.c1.r0_to_r2",
            ),
        )
        self.assertEqual(
            rank0.gpu_steps[1].publish,
            ("recursive.s1.c0.r0_to_r2",),
        )
        first_reduce = rank0.gpu_steps[1].operations[0]
        self.assertEqual(
            first_reduce.destinations[0].kind,
            BufferKind.SCRATCH,
        )
        final_reduce = rank0.gpu_steps[3].operations[0]
        self.assertEqual(
            final_reduce.sources[0].kind,
            BufferKind.SCRATCH,
        )
        self.assertEqual(
            final_reduce.destinations[0].kind,
            BufferKind.OUTPUT,
        )
        requirements = bind_resource_requirements(
            schedule, 16 << 20
        )
        self.assertEqual(requirements.fifo_slot_bytes, 8 << 20)
        self.assertEqual(requirements.scratch_bytes, 16 << 20)

    def test_inplace_final_write_waits_for_stage_zero_input_send(self) -> None:
        schedule = build_recursive_exchange(
            nranks=4,
            config=RecursiveExchangeConfig(
                chunk_count=2,
                sm_allocation=24,
                inplace=True,
            ),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        rank0 = schedule.rank_map[0]
        self.assertEqual(
            rank0.gpu_steps[3].wait_send_completed,
            ("recursive.s0.c0.r0_to_r1",),
        )
        graph = _timing_graph(schedule, 16 << 20)
        self.assertIn(
            "recursive.s0.c0.r0_to_r1.send_completed",
            graph.operation_map["rank0.stage1.chunk0.entry"].deps,
        )

    def test_np8_intermediate_scratch_overwrite_waits_for_send(self) -> None:
        schedule = build_recursive_exchange(
            nranks=8,
            config=RecursiveExchangeConfig(
                chunk_count=2,
                sm_allocation=24,
            ),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        rank0 = schedule.rank_map[0]
        intermediate = next(
            step
            for step in rank0.gpu_steps
            if step.id == "rank0.stage1.chunk0"
        )
        self.assertEqual(
            intermediate.wait_send_completed,
            ("recursive.s1.c0.r0_to_r2",),
        )
        graph = _timing_graph(schedule, 16 << 20)
        self.assertIn(
            "recursive.s1.c0.r0_to_r2.send_completed",
            graph.operation_map[intermediate.id + ".entry"].deps,
        )

    def test_rejects_non_power_of_two_and_excessive_chunks(self) -> None:
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            build_recursive_exchange(
                nranks=3,
                config=RecursiveExchangeConfig(2, 24),
                min_message_bytes=1 << 20,
                max_message_bytes=16 << 20,
            )
        with self.assertRaisesRegex(ValueError, "connection depth"):
            build_recursive_exchange(
                nranks=4,
                config=RecursiveExchangeConfig(5, 24),
                min_message_bytes=1 << 20,
                max_message_bytes=16 << 20,
            )


class RingRsRingAgExecutableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = build_ring_rs_ring_ag(
            nranks=4,
            config=RingRsRingAgConfig(2, 24),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )

    def test_stage_major_rs_and_ring_ag_control_shape(self) -> None:
        rank0 = self.schedule.rank_map[0]
        self.assertEqual(
            rank0.proxy_transfers,
            (
                "ring.rs.wave0.owner3.c0.r0_to_r1",
                "ring.rs.wave0.owner3.c1.r0_to_r1",
                "ring.rs.wave1.owner2.c0.r0_to_r1",
                "ring.rs.wave1.owner2.c1.r0_to_r1",
                "ring.rs.wave2.owner1.c0.r0_to_r1",
                "ring.rs.wave2.owner1.c1.r0_to_r1",
                "ring.ag.first.c0.r0_to_r1",
                "ring.ag.first.c1.r0_to_r1",
                "ring.ag.wave1.owner3.r0_to_r1",
                "ring.ag.wave2.owner2.r0_to_r1",
            ),
        )
        final_reductions = tuple(
            step
            for step in rank0.gpu_steps
            if ".rs.wave2." in step.id
        )
        self.assertEqual(
            tuple(step.publish for step in final_reductions),
            (
                ("ring.ag.first.c0.r0_to_r1",),
                ("ring.ag.first.c1.r0_to_r1",),
            ),
        )
        first_ag = tuple(
            step
            for step in rank0.gpu_steps
            if ".ag.first." in step.id
        )
        self.assertEqual(first_ag[0].publish, ())
        self.assertEqual(
            first_ag[1].publish,
            ("ring.ag.wave1.owner3.r0_to_r1",),
        )
        self.assertTrue(
            all(not step.operations for step in first_ag)
        )

    def test_resources_and_simulated_forwarding_dependency(self) -> None:
        requirements = bind_resource_requirements(
            self.schedule, 16 << 20
        )
        self.assertEqual(requirements.fifo_slot_bytes, 2 << 20)
        self.assertEqual(requirements.scratch_bytes, 0)
        graph = _timing_graph(self.schedule, 16 << 20)
        self.assertIn(
            "ring.ag.first.c1.r3_to_r0.recv_completed",
            graph.operation_map["rank0.ag.first.chunk1.entry"].deps,
        )
        self.assertIn(
            "rank0.ag.first.chunk1.exit",
            graph.operation_map[
                "ring.ag.wave1.owner3.r0_to_r1.issue"
            ].deps,
        )

    def test_explorer_uses_same_schedule_for_plan_and_simulation(self) -> None:
        candidate = build_ring_rs_ring_ag_candidate(
            nranks=4,
            representative_message_bytes=16 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            cost_model=SyntheticCostModel(),
            inplace=True,
        )
        self.assertEqual(candidate.plan["format"], "ce-connection-v2")
        self.assertEqual(candidate.plan["buffer_aliasing"], "exact")
        self.assertEqual(
            candidate.plan["transfers"],
            pipeline_to_plan_dict(candidate.pipeline)[
                "transfers"
            ],
        )
        self.assertGreater(candidate.latency_us, 0.0)

    def test_rejects_excessive_chunks(self) -> None:
        with self.assertRaisesRegex(ValueError, "connection depth"):
            build_ring_rs_ring_ag(
                nranks=4,
                config=RingRsRingAgConfig(5, 24),
                min_message_bytes=1 << 20,
                max_message_bytes=16 << 20,
            )


class RingRsPairwiseAgExecutableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = build_ring_rs_pairwise_ag(
            nranks=4,
            config=RingRsPairwiseAgConfig(2, 24),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )

    def test_specific_publication_and_proxy_shape(self) -> None:
        rank0 = self.schedule.rank_map[0]
        final_reductions = tuple(
            step
            for step in rank0.gpu_steps
            if ".rs.wave2." in step.id
        )
        self.assertEqual(
            final_reductions[0].publish,
            ("pairwise.ag.first.c0.r0_to_r1",),
        )
        self.assertEqual(
            final_reductions[1].publish,
            (
                "pairwise.ag.first.c1.r0_to_r1",
                "pairwise.ag.wave1.r0_to_r2",
                "pairwise.ag.wave2.r0_to_r3",
            ),
        )
        self.assertEqual(
            rank0.proxy_transfers[-4:],
            (
                "pairwise.ag.first.c0.r0_to_r1",
                "pairwise.ag.first.c1.r0_to_r1",
                "pairwise.ag.wave1.r0_to_r2",
                "pairwise.ag.wave2.r0_to_r3",
            ),
        )
        self.assertEqual(
            rank0.gpu_steps[-1].consume,
            (
                "pairwise.ag.wave1.r2_to_r0",
                "pairwise.ag.wave2.r1_to_r0",
            ),
        )
        self.assertFalse(rank0.gpu_steps[-1].operations)
        self.assertFalse(rank0.gpu_steps[-1].publish)

    def test_explorer_serializes_the_simulated_schedule(self) -> None:
        candidate = build_ring_rs_pairwise_ag_candidate(
            nranks=4,
            representative_message_bytes=16 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            cost_model=SyntheticCostModel(),
            inplace=True,
        )
        self.assertEqual(candidate.plan["format"], "ce-connection-v2")
        self.assertEqual(candidate.plan["buffer_aliasing"], "exact")
        self.assertEqual(
            candidate.plan,
            pipeline_to_plan_dict(candidate.pipeline),
        )
        self.assertGreater(candidate.latency_us, 0.0)


class RingRsRecursiveDoublingAgExecutableTest(unittest.TestCase):
    def test_first_wave_is_chunked_then_ranges_double(self) -> None:
        schedule = build_ring_rs_recursive_doubling_ag(
            nranks=8,
            config=RingRsRecursiveDoublingAgConfig(2, 24),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        rank0 = schedule.rank_map[0]
        final_reductions = tuple(
            step
            for step in rank0.gpu_steps
            if ".rs.wave6." in step.id
        )
        self.assertEqual(
            tuple(step.publish for step in final_reductions),
            (
                ("recursive_doubling.ag.first.c0.r0_to_r1",),
                ("recursive_doubling.ag.first.c1.r0_to_r1",),
            ),
        )
        self.assertEqual(
            rank0.gpu_steps[-3].publish,
            ("recursive_doubling.ag.owned2.base0.r0_to_r2",),
        )
        self.assertEqual(
            rank0.gpu_steps[-2].publish,
            ("recursive_doubling.ag.owned4.base0.r0_to_r4",),
        )
        self.assertFalse(rank0.gpu_steps[-1].publish)
        transfers = schedule.transfer_map
        self.assertEqual(
            transfers[
                "recursive_doubling.ag.owned2.base0.r0_to_r2"
            ].extent.length_units,
            4,
        )
        self.assertEqual(
            transfers[
                "recursive_doubling.ag.owned4.base0.r0_to_r4"
            ].extent.length_units,
            8,
        )

    def test_explorer_and_power_of_two_legality(self) -> None:
        candidate = build_ring_rs_recursive_doubling_ag_candidate(
            nranks=4,
            representative_message_bytes=16 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            cost_model=SyntheticCostModel(),
        )
        self.assertEqual(
            candidate.plan,
            pipeline_to_plan_dict(candidate.pipeline),
        )
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            build_ring_rs_recursive_doubling_ag(
                nranks=3,
                config=RingRsRecursiveDoublingAgConfig(2, 24),
                min_message_bytes=1 << 20,
                max_message_bytes=16 << 20,
            )


class PairwiseRsExecutableTest(unittest.TestCase):
    def test_dp_matches_complete_template_exhaustive_oracle(self) -> None:
        model = SyntheticCostModel(
            transfer_startup_us=1.7,
            reduction_startup_us=0.9,
            control_us=0.15,
            transfer_recv_completion_latency_us=0.4,
        )
        builders = {
            "ring": build_pairwise_rs_ring_ag,
            "pairwise": build_pairwise_rs_pairwise_ag,
            "recursive_doubling":
                build_pairwise_rs_recursive_doubling_ag,
        }
        choices = _compositions(3)
        for topology, builder in builders.items():
            with self.subTest(topology=topology):
                optimized = optimize_pairwise_rs_grouping(
                    nranks=4,
                    representative_message_bytes=4 << 20,
                    structural=PairwiseRsStructuralConfig(2, 24),
                    allgather_topology=topology,
                    cost_model=model,
                )
                optimized_schedule = builder(
                    nranks=4,
                    config=optimized,
                    min_message_bytes=4 << 20,
                    max_message_bytes=4 << 20,
                )
                optimized_latency = simulate(
                    optimized_schedule, 4 << 20, model
                ).latency_us
                oracle = min(
                    simulate(
                        builder(
                            nranks=4,
                            config=PairwiseRsConfig(
                                2, grouping, 24
                            ),
                            min_message_bytes=4 << 20,
                            max_message_bytes=4 << 20,
                        ),
                        4 << 20,
                        model,
                    ).latency_us
                    for grouping in product(choices, repeat=2)
                )
                self.assertAlmostEqual(optimized_latency, oracle)

    def test_candidate_and_standalone_reduce_scatter(self) -> None:
        candidate = build_pairwise_rs_candidate(
            nranks=4,
            representative_message_bytes=4 << 20,
            min_valid_message_bytes=1 << 20,
            max_valid_message_bytes=16 << 20,
            chunk_count=2,
            sm_allocation=24,
            allgather_topology="pairwise",
            cost_model=SyntheticCostModel(),
            inplace=True,
        )
        self.assertEqual(
            candidate.plan,
            pipeline_to_plan_dict(candidate.pipeline),
        )
        self.assertEqual(
            len(candidate.pipeline.metadata["reduction_groups"]), 2
        )
        standalone = build_pairwise_reduce_scatter(
            nranks=4,
            config=PairwiseRsConfig(2, ((1, 2), (2, 1)), 24),
            min_message_bytes=1 << 20,
            max_message_bytes=16 << 20,
        )
        self.assertEqual(standalone.collective, "reducescatter")
        self.assertEqual(
            bind_resource_requirements(
                standalone, 16 << 20
            ).scratch_bytes,
            0,
        )
        self.assertGreater(
            simulate(
                standalone, 16 << 20, SyntheticCostModel()
            ).latency_us,
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
