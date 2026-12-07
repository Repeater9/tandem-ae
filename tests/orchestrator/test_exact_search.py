"""Regression and exhaustive checks for the exact search moved out of results/."""
import hashlib
import json
import math
from pathlib import Path
import time
import unittest

from orchestrator import search as frontier
from orchestrator.artifacts.plan import BoundResourceRequirements
from orchestrator.profile_loader import load_profile_cost_model
from orchestrator.simulation import simulator
from orchestrator.simulation.completion_bound import CompletionBound, BusyCompletionBound
from orchestrator.simulation.symmetry import project
from orchestrator.simulation.events import EventSimulator
from orchestrator.simulation.group_program import GroupProgram
from orchestrator.simulation.grouping import GroupingState
from orchestrator.templates.executable import (
    PairwiseRsConfig, build_pairwise_rs_recursive_doubling_ag,
    build_pairwise_rs_pairwise_ag, build_pairwise_rs_ring_ag,
)

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / 'results/cost_profiler'


def check(model,builder,nranks,chunks,size,sm,inplace=False,bound_class=CompletionBound,prefix=()):
    remote = nranks-1
    def build(rows):
        return builder(nranks=nranks,config=PairwiseRsConfig(chunks,rows,sm,inplace),
                       min_message_bytes=size,max_message_bytes=size)
    schedule = build(((remote,),)*chunks)
    graph = simulator._derive_timing_graph(schedule,size,component_control=True)
    projection = project(schedule,graph,GroupProgram(schedule,graph,chunks,remote),model)
    program = projection.program
    initial = EventSimulator(projection.graph,model,sm)
    initial.order_index = program.priorities
    initial.run(until=('rank0.entry_publish.exit',),blocked=program.blocked(0,0))
    bound = bound_class(schedule,initial,chunks,remote)
    for chunk,row in enumerate(prefix):
        consumed = 0
        for ordinal,group in enumerate(row):
            initial,targets,blocked = program.select(initial,chunk=chunk,
                consumed=consumed,ordinal=ordinal,size=group)
            initial.run(until=targets,blocked=blocked)
            consumed += group
        assert consumed==remote
    counts = {'states':0,'edges':0,'plans':0,'busy_state_checks':0}
    min_slack = math.inf
    replay_error = 0.

    def visit(state,chunk,consumed):
        nonlocal min_slack,replay_error
        counts['states'] += 1
        ordinary = bound(state)
        if chunk == chunks:
            tail = state.simulator.fork()
            tail.run()
            for certificate in bound.busy_certificates:
                assert tail.trace[certificate['transfer']].issued_while_busy, certificate
                counts['busy_state_checks'] += 1
            replay = simulator.simulate(build(state.groups),size,model).latency_us
            replay_error = max(replay_error,abs(tail.time-replay))
            assert math.isclose(tail.time,replay,abs_tol=1e-9,rel_tol=1e-12)
            best = tail.time
            counts['plans'] += 1
        else:
            best = math.inf
            for size_group in range(1,remote-consumed+1):
                lower = bound(state,next_group=(chunk,size_group))
                sim,targets,blocked = program.select(state.simulator,chunk=chunk,
                    consumed=consumed,ordinal=len(state.groups[chunk]),size=size_group)
                sim.run(until=targets,blocked=blocked)
                rows = list(state.groups)
                rows[chunk] += (size_group,)
                final = consumed+size_group==remote
                value = visit(GroupingState(sim,tuple(rows)),chunk+1 if final else chunk,
                              0 if final else consumed+size_group)
                counts['edges'] += 1
                slack = value-lower
                min_slack = min(min_slack,slack)
                assert slack >= -max(1e-9,abs(value)*1e-12), (builder.__name__,sm,state.groups,size_group,lower,value)
                best = min(best,value)
        min_slack = min(min_slack,best-ordinary)
        assert ordinary <= best+max(1e-9,abs(best)*1e-12), (builder.__name__,sm,state.groups,ordinary,best)
        return best

    started = time.perf_counter()
    initial_state = GroupingState(initial,tuple(prefix)+((),)*(chunks-len(prefix)))
    initial_lower = bound(initial_state)
    best = visit(initial_state,len(prefix),0)
    result = {'template':schedule.metadata['template'],'nranks':nranks,'chunks':chunks,
              'bytes':size,'sm':sm,'backend':model.control.backend,'inplace':inplace,
              'fixed_prefix':prefix,
              'initial_bound_us':initial_lower,'optimum_us':best,**counts,
              'busy_certificates':bound.busy_certificates,
              'minimum_slack_us':min_slack,'max_full_rank_replay_error_us':replay_error,
              'seconds':time.perf_counter()-started}
    return result



@unittest.skipUnless((PROFILE / 'overlap/costs.csv').exists(), 'requires current measured profile')
class ExactSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_profile_cost_model(PROFILE, backend='gdr', datatype='bfloat16')

    def test_matches_saved_exact_searches(self):
        fixtures = json.loads((Path(__file__).with_name('exact_search_reference.json')).read_text())
        for row in fixtures:
            with self.subTest(nranks=row['nranks'], template=row['template'], sm=row['sm']):
                common = dict(nranks=row['nranks'], size=row['size_mib'] * 2**20,
                              sm=row['sm'], chunks=row['chunks'], minimum=2**20,
                              maximum=1024*2**20, model=self.model,
                              resource_limits=BoundResourceRequirements(256*2**20,1024*2**20))
                factories = (frontier._reduce_scatter_candidate_factories(**common)
                             if row['mode'] == 'reduce_scatter_out_of_place' else
                             frontier._allreduce_candidate_factories(**common, inplace=False))
                result = dict(factories)[row['template']]()
                self.assertEqual(result.latency_us, row['predicted_latency_us'])
                self.assertEqual(json.loads(json.dumps(result.pipeline.metadata.get('reduction_groups', []))),
                                 row['reduction_groups'])
                self.assertEqual(result.pipeline.metadata.get('grouping_search', {}), row['grouping_search'])
                content = (json.dumps(dict(result.plan), indent=2) + '\n').encode()
                self.assertEqual(hashlib.sha256(content).hexdigest(), row['plan_sha256'])

    def test_bounds_and_projection_against_exhaustive_continuations(self):
        for builder, nranks, chunks, size, sm, inplace in (
            (build_pairwise_rs_recursive_doubling_ag, 4, 2, 16, 8, False),
            (build_pairwise_rs_pairwise_ag, 4, 2, 16, 24, False),
            (build_pairwise_rs_ring_ag, 4, 2, 16, 8, False),
            (build_pairwise_rs_recursive_doubling_ag, 8, 1, 256, 8, False),
            (build_pairwise_rs_recursive_doubling_ag, 4, 5, 20, 8, True),
        ):
            with self.subTest(builder=builder.__name__, nranks=nranks, chunks=chunks):
                check(self.model, builder, nranks, chunks, size*2**20, sm,
                      inplace=inplace, bound_class=BusyCompletionBound)


if __name__ == '__main__':
    unittest.main()
