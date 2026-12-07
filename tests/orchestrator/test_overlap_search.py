from __future__ import annotations

import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from tests.profiler.test_coordination_cost_model import write_components
from tests.profiler.test_schedule_profile_loader import write_profile
from tests.orchestrator.test_pipelines import _compositions
from orchestrator.artifacts.plan import BoundResourceRequirements
from orchestrator.costs import (
    CeServiceModel, ComponentControlModel, ConstantCurve, CostOutOfRange,
    OverlapRates, OverlapServiceModel, PiecewiseLinearCurve, ProfileCostModel,
    ReductionServiceModel, SyntheticCostModel,
)
from orchestrator.evaluator import evaluate
from orchestrator.profile_loader import ProfileError, referenced_profile_files
from orchestrator.schema import OpKind, ScheduleBuilder
from orchestrator.simulation import simulate
from orchestrator.simulation.events import EventSimulator
from orchestrator.simulation.group_program import GroupProgram
from orchestrator.simulation.simulator import _derive_timing_graph
from orchestrator.templates.executable import (
    DirectReplicateReduceConfig, DirectReplicateReduceStructuralConfig,
    PairwiseRsConfig, PairwiseRsStructuralConfig, RecursiveExchangeConfig,
    build_recursive_exchange,
    build_direct_replicate_reduce, build_pairwise_reduce_scatter,
    build_pairwise_rs_ring_ag, build_pairwise_rs_pairwise_ag,
    build_pairwise_rs_recursive_doubling_ag,
    optimize_direct_replicate_reduce, optimize_pairwise_rs_grouping,
)


class PairCost:
    def __init__(self, ce_rate=.05, reduction_rate=.025):
        self.ce_rate = ce_rate
        self.reduction_rate = reduction_rate

    def cost_us(self, operation, sm):
        if operation.kind is OpKind.TRANSFER:
            return 10.0
        if operation.kind is OpKind.REDUCTION:
            return 20.0
        return operation.metadata.get('duration', 0.0)

    def overlap_rates(self, ce_bytes, reduction_bytes, **kwargs):
        return OverlapRates(self.ce_rate, self.reduction_rate)


def pair_graph(*, reduction_start=0.0, two_copies=False):
    builder = ScheduleBuilder('pair', {'sm_allocation': 8})
    builder.add('ce1', OpKind.TRANSFER, resource='ce', size_bytes=128)
    if two_copies:
        builder.add('ce2', OpKind.TRANSFER, resource='ce', size_bytes=256)
    builder.add('release', OpKind.CONTROL, metadata={'duration': reduction_start})
    builder.add('reduce', OpKind.REDUCTION, resource='sm', size_bytes=128,
                sources=2, deps=('release',))
    return builder.build()


class ProgressSimulationTests(unittest.TestCase):
    def test_ce_finishes_first_then_reduction_recovers_solo_rate(self):
        result = evaluate(pair_graph(), PairCost())
        self.assertAlmostEqual(result.trace['ce1'].finish_us, 20)
        self.assertAlmostEqual(result.trace['reduce'].finish_us, 30)
        self.assertAlmostEqual(result.trace['reduce'].overlap_us, 20)

    def test_reduction_finishes_first_then_ce_recovers_solo_rate(self):
        result = evaluate(pair_graph(), PairCost(reduction_rate=.2))
        self.assertAlmostEqual(result.trace['reduce'].finish_us, 5)
        self.assertAlmostEqual(result.trace['ce1'].finish_us, 12.5)

    def test_staggered_start_preserves_solo_prefix(self):
        result = evaluate(pair_graph(reduction_start=5), PairCost())
        self.assertAlmostEqual(result.trace['ce1'].finish_us, 15)
        self.assertAlmostEqual(result.trace['reduce'].finish_us, 30)

    def test_pair_rates_change_when_another_copy_starts(self):
        class Cost(PairCost):
            def overlap_rates(self, ce_bytes, reduction_bytes, **kwargs):
                return OverlapRates(.05, .025) if ce_bytes == 128 else OverlapRates(.1, .05)
        result = evaluate(pair_graph(two_copies=True), Cost())
        self.assertAlmostEqual(result.trace['ce1'].finish_us, 20)
        self.assertAlmostEqual(result.trace['ce2'].finish_us, 30)
        self.assertAlmostEqual(result.trace['reduce'].finish_us, 30)

    def test_resuming_preserves_partial_progress(self):
        graph = pair_graph(two_copies=True)
        simulator = EventSimulator(graph, PairCost(), 8)
        simulator.run(until=('ce1',))
        self.assertAlmostEqual(simulator.active['reduce'].remaining, .5)
        fork = simulator.fork()
        fork.run()
        self.assertEqual(fork.result().trace, evaluate(graph, PairCost()).trace)
        self.assertNotIn('reduce', simulator.trace)
        # Completing a sibling must not consume this branch's dependency
        # counts or ready set, even when their graph indexes are shared.
        sibling = simulator.fork(graph)
        sibling.run()
        simulator.run()
        self.assertEqual(sibling.result().trace, fork.result().trace)
        self.assertEqual(simulator.result().trace, fork.result().trace)

    def test_reused_nodes_preserve_prior_graphs_and_update_changed_semantics(self):
        cache = {}

        def graph(delay, wait_for_copy):
            builder = ScheduleBuilder('reuse', {'sm_allocation': 8}, operation_cache=cache)
            builder.add('ce', OpKind.TRANSFER, resource='ce', size_bytes=128)
            builder.add('release', OpKind.CONTROL, metadata={'duration': delay})
            builder.add('reduce', OpKind.REDUCTION, resource='sm', size_bytes=128,
                        sources=2, deps=('ce', 'release') if wait_for_copy else ('release',))
            return builder.build()

        initial = graph(0, False)
        initial_trace = evaluate(initial, PairCost()).trace
        delayed = graph(5, True)
        self.assertIs(initial.operation_map['ce'], delayed.operation_map['ce'])
        self.assertIsNot(initial.operation_map['reduce'], delayed.operation_map['reduce'])
        self.assertEqual(evaluate(delayed, PairCost()).makespan_us, 30)
        self.assertEqual(evaluate(initial, PairCost()).trace, initial_trace)
        restored = graph(0, False)
        self.assertEqual(evaluate(restored, PairCost()).trace, initial_trace)

    def test_overlap_changes_queue_state_at_api_return(self):
        class Cost(PairCost):
            def transfer_us(self, size_bytes, state='idle', **kwargs):
                return 10 if state == 'idle' else 12
        builder = ScheduleBuilder('busy', {'sm_allocation': 8})
        builder.add('issue1', OpKind.CONTROL)
        builder.add('ce1', OpKind.TRANSFER, resource='ce', size_bytes=128,
                    deps=('issue1',), metadata={'issue_op': 'issue1'})
        builder.add('issue2', OpKind.CONTROL, metadata={'duration': 15})
        builder.add('ce2', OpKind.TRANSFER, resource='ce', size_bytes=128,
                    deps=('issue2',), metadata={'issue_op': 'issue2'})
        builder.add('reduce', OpKind.REDUCTION, resource='sm', size_bytes=128, sources=2)
        result = evaluate(builder.build(), Cost())
        self.assertTrue(result.trace['ce2'].issued_while_busy)
        self.assertEqual(result.trace['ce2'].solo_duration_us, 12)


class InterferenceCost(SyntheticCostModel):
    """Group-specific rates include acceleration as well as slowdown."""

    def overlap_rates(self, ce_bytes, reduction_bytes, *, sources, sm_allocation, state):
        ce = self.transfer_us(ce_bytes, state=state)
        reduction = self.reduction_us(reduction_bytes, sources=sources, sm_allocation=sm_allocation)
        return OverlapRates(1 / (ce * {2: 2.0, 3: 1.3, 4: .9}.get(sources, 1.4)),
                            1 / (reduction * {2: .65, 3: 1.6, 4: 1.1}.get(sources, 1.3)))


class SimulatedGroupingTests(unittest.TestCase):
    def test_incremental_decisions_match_fresh_graphs_through_fifo_reuse_and_all_tails(self):
        nranks, chunks, size = 4, 5, 5120
        choices = ((1, 2), (2, 1), (1, 1, 1), (3,), (2, 1))
        variants = [(build_pairwise_reduce_scatter, PairwiseRsConfig, False)]
        variants.extend((builder, config, inplace)
                        for builder, config in (
                            (build_direct_replicate_reduce, DirectReplicateReduceConfig),
                            (build_pairwise_rs_ring_ag, PairwiseRsConfig),
                            (build_pairwise_rs_pairwise_ag, PairwiseRsConfig),
                            (build_pairwise_rs_recursive_doubling_ag, PairwiseRsConfig))
                        for inplace in (False, True))
        for builder, config, inplace in variants:
            with self.subTest(template=builder.__name__, inplace=inplace):
                def build(groups):
                    return builder(nranks=nranks, config=config(chunks, groups, 8, inplace),
                                   min_message_bytes=size, max_message_bytes=size)
                model = self.model()
                seed = build(((3,),) * chunks)
                graph = _derive_timing_graph(seed, size)
                program = GroupProgram(seed, graph, chunks, 3)
                state = EventSimulator(graph, model, 8)
                state.order_index = program.priorities
                state.run(until=tuple(f'{p.gpu_steps[0].id}.exit' for p in seed.rank_programs),
                          blocked=program.blocked(0, 0))
                chosen = [() for _ in range(chunks)]
                for chunk, row in enumerate(choices):
                    consumed = 0
                    for ordinal, group in enumerate(row):
                        parent = state
                        parent_key = parent.continuation_key()
                        state, targets, blocked = program.select(
                            parent, chunk=chunk, consumed=consumed, ordinal=ordinal, size=group)
                        chosen[chunk] += (group,)
                        consumed += group
                        filled = tuple(row + ((3-sum(row),) if sum(row) < 3 else ()) for row in chosen)
                        fresh_graph = _derive_timing_graph(build(filled), size)
                        self.assertEqual(dict(state.operations), dict(fresh_graph.operation_map))
                        expected = EventSimulator(fresh_graph, model, 8)
                        expected.run(until=targets, blocked=blocked)
                        state.run(until=targets, blocked=blocked)
                        self.assertEqual(state.time, expected.time)
                        self.assertEqual(state.trace, expected.trace)
                        self.assertEqual(state.continuation_key(), expected.continuation_key())
                        self.assertEqual(parent.continuation_key(), parent_key)
                state.run()
                expected.run()
                self.assertEqual(state.trace, expected.trace)
                self.assertEqual(state.result(), expected.result())

    def model(self):
        return InterferenceCost(
            transfer_startup_us=3, reduction_startup_us=2,
            transfer_issue_latency_us=.4, transfer_event_latency_us=.1,
            transfer_busy_penalty_latency_us=1, control_us=.15,
            transfer_recv_completion_latency_us=1.7,
            transfer_sender_publish_latency_us=.8,
            transfer_sender_completion_latency_us=2.1,
        )

    def assert_oracle(self, builder, optimize, config, *, nranks=4, chunks=2, size=4096, model=None):
        model = model if model is not None else self.model()
        result = optimize(model)
        expected = min(
            simulate(builder(nranks=nranks, config=config(groups),
                             min_message_bytes=size, max_message_bytes=size), size, model).latency_us
            for groups in product(_compositions(nranks-1), repeat=chunks)
        )
        replay = simulate(builder(nranks=nranks, config=result,
                                  min_message_bytes=size, max_message_bytes=size), size, model)
        self.assertAlmostEqual(replay.latency_us, expected, places=9)
        self.assertAlmostEqual(result.grouping_search.latency_us, replay.latency_us, places=9)
        self.assertGreater(result.grouping_search.statistics['pruned_labels']
                           + result.grouping_search.statistics['bound_pruned_labels'], 0)
        self.assertTrue(any(entry.overlap_us > 0 for entry in replay.evaluation.trace.values()))

    def test_measured_rate_completion_bound_preserves_exhaustive_optimum(self):
        base = self.model()
        sizes = (256, 512, 1024, 2048, 4096)
        model = ProfileCostModel(
            ce=CeServiceModel({state: PiecewiseLinearCurve(tuple(
                (size, base.transfer_us(size, state=state)) for size in sizes
            )) for state in ('idle', 'busy')}),
            reduction=ReductionServiceModel({(8, sources): PiecewiseLinearCurve(tuple(
                (size, base.reduction_us(size, sources=sources, sm_allocation=8)) for size in sizes
            )) for sources in (2, 3, 4)}),
            control=ComponentControlModel(
                backend='gdr', ce_api=ConstantCurve(.4), ce_submit_to_start=ConstantCurve(-.2),
                ce_completion_to_host=ConstantCurve(.8), sender_gpu_to_host=.4,
                sender_host_to_gpu=1., receiver_gpu_to_host=1.2, receiver_host_to_gpu=.9,
                proxy_to_proxy=.3, receiver_gpu_to_sender_host=1.2,
                sender_numa=0, receiver_numa=0,
            ),
            overlap=OverlapServiceModel({
                (8, sources, ce, reduction, state): base.overlap_rates(
                    ce, reduction, sources=sources, sm_allocation=8, state=state)
                for ce in sizes for reduction in sizes for sources in (2, 3, 4)
                for state in ('idle', 'busy')
            }),
        )
        for topology, builder in (
            (None, build_pairwise_reduce_scatter), ('ring', build_pairwise_rs_ring_ag),
            ('pairwise', build_pairwise_rs_pairwise_ag),
            ('recursive_doubling', build_pairwise_rs_recursive_doubling_ag),
        ):
            with self.subTest(topology=topology):
                self.assert_oracle(
                    builder,
                    lambda cost: optimize_pairwise_rs_grouping(
                        nranks=4, representative_message_bytes=4096,
                        structural=PairwiseRsStructuralConfig(2, 8),
                        allgather_topology=topology, cost_model=cost),
                    lambda groups: PairwiseRsConfig(2, groups, 8), model=model,
                )
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                self.assert_oracle(
                    build_direct_replicate_reduce,
                    lambda cost: optimize_direct_replicate_reduce(
                        nranks=4, representative_message_bytes=4096,
                        structural=DirectReplicateReduceStructuralConfig(2, 8, inplace), cost_model=cost),
                    lambda groups: DirectReplicateReduceConfig(2, groups, 8, inplace), model=model,
                )

    def test_pairwise_grouping_matches_full_execution_oracle_for_all_tails(self):
        for topology, builder in (
            (None, build_pairwise_reduce_scatter), ('ring', build_pairwise_rs_ring_ag),
            ('pairwise', build_pairwise_rs_pairwise_ag),
            ('recursive_doubling', build_pairwise_rs_recursive_doubling_ag),
        ):
            with self.subTest(topology=topology):
                self.assert_oracle(
                    builder,
                    lambda model: optimize_pairwise_rs_grouping(
                        nranks=4, representative_message_bytes=4096,
                        structural=PairwiseRsStructuralConfig(2, 8),
                        allgather_topology=topology, cost_model=model),
                    lambda groups: PairwiseRsConfig(2, groups, 8),
                )

    def test_direct_grouping_matches_oracle_in_both_aliasing_modes(self):
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                self.assert_oracle(
                    build_direct_replicate_reduce,
                    lambda model: optimize_direct_replicate_reduce(
                        nranks=4, representative_message_bytes=4096,
                        structural=DirectReplicateReduceStructuralConfig(2, 8, inplace),
                        cost_model=model),
                    lambda groups: DirectReplicateReduceConfig(2, groups, 8, inplace),
                )

    def test_fifo_and_event_slot_reuse_remain_in_dp_state(self):
        self.assert_oracle(
            build_pairwise_reduce_scatter,
            lambda model: optimize_pairwise_rs_grouping(
                nranks=3, representative_message_bytes=960,
                structural=PairwiseRsStructuralConfig(5, 8),
                allgather_topology=None, cost_model=model),
            lambda groups: PairwiseRsConfig(5, groups, 8), nranks=3, chunks=5, size=960,
        )

    def test_final_objective_drains_sender_notifications(self):
        model = InterferenceCost(transfer_sender_completion_latency_us=100)
        result = optimize_pairwise_rs_grouping(
            nranks=4, representative_message_bytes=4096,
            structural=PairwiseRsStructuralConfig(2, 8), allgather_topology=None,
            cost_model=model,
        )
        schedule = build_pairwise_reduce_scatter(nranks=4, config=result,
                                                  min_message_bytes=4096, max_message_bytes=4096)
        replay = simulate(schedule, 4096, model)
        last_reduction = max(e.finish_us for e in replay.evaluation.trace.values()
                             if e.kind is OpKind.REDUCTION)
        self.assertGreater(result.grouping_search.latency_us, last_reduction)
        self.assertAlmostEqual(result.grouping_search.latency_us, replay.latency_us)

    def test_grouping_respects_scratch_limit_during_selection(self):
        class SplitCost(InterferenceCost):
            def reduction_us(self, size_bytes, *, sources, **kwargs):
                return {2: 1.0, 3: 2.0, 4: 100.0}[sources]
        model = SplitCost()
        unconstrained = optimize_direct_replicate_reduce(
            nranks=4, representative_message_bytes=4096,
            structural=DirectReplicateReduceStructuralConfig(2, 8, True), cost_model=model,
        )
        self.assertNotEqual(unconstrained.reduction_groups, ((3,), (3,)))
        result = optimize_direct_replicate_reduce(
            nranks=4, representative_message_bytes=4096,
            structural=DirectReplicateReduceStructuralConfig(2, 8, True),
            cost_model=model, resource_limits=BoundResourceRequirements(4096, 0),
        )
        self.assertEqual(result.reduction_groups, ((3,), (3,)))
        self.assertGreater(result.grouping_search.statistics['rejected_transitions'], 0)

    def test_template_without_grouping_uses_overlap_simulation(self):
        class SoloCost(InterferenceCost):
            def overlap_rates(self, *args, **kwargs):
                return None
        schedule = build_recursive_exchange(
            nranks=4, config=RecursiveExchangeConfig(2, 8),
            min_message_bytes=4096, max_message_bytes=4096,
        )
        overlap = simulate(schedule, 4096, InterferenceCost())
        solo = simulate(schedule, 4096, SoloCost())
        self.assertNotEqual(overlap.latency_us, solo.latency_us)
        self.assertTrue(any(entry.overlap_us > 0 for entry in overlap.evaluation.trace.values()))

    def test_missing_pair_rejects_only_affected_grouping_branches(self):
        class Cost(InterferenceCost):
            def overlap_rates(self, *args, sources, **kwargs):
                if sources == 2:
                    raise CostOutOfRange('fixture missing pair')
                return super().overlap_rates(*args, sources=sources, **kwargs)
        result = optimize_pairwise_rs_grouping(
            nranks=4, representative_message_bytes=4096,
            structural=PairwiseRsStructuralConfig(2, 8), allgather_topology=None,
            cost_model=Cost(),
        )
        self.assertGreater(result.grouping_search.statistics['rejected_transitions'], 0)
        self.assertGreater(result.grouping_search.latency_us, 0)


class OverlapLoadingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_profile(self.root)
        write_components(self.root)

    def write_overlap(self, second_status='ok'):
        path = self.root / 'overlap/costs.csv'
        path.parent.mkdir(exist_ok=True)
        rows = []
        for gpu, samples, overlap, ce_rate, reduction_rate in ((0, 2, 10, .05, .02), (1, 4, 20, .1, .04)):
            row = dict(datatype='float16', blocks=4, sources=2, reduction_bytes=100,
                       ce_bytes=100, state='idle', gpu=gpu, status='ok',
                       usable_samples=samples, overlap_us=overlap, ce_solo_us=2,
                       reduction_solo_us=10, ce_rate_per_us=ce_rate, reduction_rate_per_us=reduction_rate)
            if gpu == 1 and second_status != 'ok':
                row.update(status=second_status, ce_rate_per_us='', reduction_rate_per_us='')
            rows.append(row)
        with path.open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_pool_progress_by_usable_overlap_exposure(self):
        path = self.write_overlap()
        model = ProfileCostModel.from_directory(self.root)
        rates = model.overlap_rates(100, 100, sources=2, sm_allocation=4, state='idle')
        self.assertAlmostEqual(rates.ce_per_us, .09)
        self.assertAlmostEqual(rates.reduction_per_us, .036)
        self.assertEqual((rates.valid_gpu_rows, rates.usable_samples), (2, 6))
        self.assertIn(path, referenced_profile_files(self.root))
        with self.assertRaises(CostOutOfRange):
            model.overlap_rates(200, 100, sources=2, sm_allocation=4, state='idle')

    def test_one_valid_gpu_is_sufficient_without_filling_flagged_rates(self):
        self.write_overlap('nonpositive_progress')
        rates = ProfileCostModel.from_directory(self.root).overlap_rates(
            100, 100, sources=2, sm_allocation=4, state='idle')
        self.assertEqual(rates.ce_per_us, .05)
        self.assertEqual(rates.valid_gpu_rows, 1)

    def test_stale_standalone_baselines_and_hashes_are_rejected(self):
        self.write_overlap()
        reduction = self.root/'reduction/executor_reduce.csv'
        original = reduction.read_text()
        reduction.write_text(original.replace('100,10', '100,11'))
        with self.assertRaisesRegex(ProfileError, 'baselines disagree'):
            ProfileCostModel.from_directory(self.root)
        reduction.write_text(original)
        (self.root/'manifest.json').write_text(json.dumps({
            'measurements': {'overlap': {'baseline_sha256': {'reduction/executor_reduce.csv': 'stale'}}}}))
        with self.assertRaisesRegex(ProfileError, 'stale overlap baseline'):
            ProfileCostModel.from_directory(self.root)

    def test_coordination_pools_components_by_sample_count(self):
        path = self.root/'control/component_summary_by_rank.csv'
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            if row['component'] == 'ce_api' and row['size_bytes'] == '300':
                row.update(mean_us='6', count='30')
        with path.open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        model = ProfileCostModel.from_directory(self.root)
        self.assertEqual(model.control.ce_api(1), 5)
        self.assertEqual(model.control.ce_api(128 << 20), 5)
        self.assertEqual(model.control.paths_us(128 << 20)['sender_gpu_to_ce_start'], 9)


if __name__ == '__main__':
    unittest.main()
