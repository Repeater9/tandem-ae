"""Verified representative-rank projection for exact grouping search.

Transfers are matched by their position in each rank's proxy program. GPU
steps are matched by their position in each rank's GPU program. Every member
of an equivalence class must have the same service semantics and the same
dependencies after projection. Unknown/asymmetric structures fail closed.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import re

from orchestrator.schema import ScheduleGraph
from orchestrator.simulation.group_program import GroupProgram, ChunkGroup
from orchestrator.simulation.events import EventSimulator


@dataclass
class Projection:
    graph: ScheduleGraph
    program: GroupProgram
    operation_ids: dict[str, str]
    final_sender: str | None = None

    def identifier(self, name):
        if name in self.operation_ids:
            return self.operation_ids[name]
        # Incremental group ordinals and canonical remaining-group IDs do not
        # exist in the original skeleton. Their rank prefixes are sufficient.
        if name.startswith('rank'):
            return re.sub(r'^rank\d+\.', 'rank0.', name)
        raise ValueError(f'unmapped operation: {name}')

    def key(self, key):
        entries = set()
        for identity, semantic, state in key:
            kind, resource, size, sources, duration = semantic
            resource = None if resource is None else re.sub(r'^rank\d+\.', 'rank0.', resource)
            if state[0] == 'pending':
                dependencies = {self.identifier(x) for x in state[1]}
                if self.final_sender and identity.endswith('.kernel.epilogue'):
                    dependencies = {d for d in dependencies if not d.endswith('.send_completed') or d == self.final_sender}
                state = ('pending', tuple(sorted(dependencies)), state[2])
            entries.add((self.identifier(identity), (kind, resource, size, sources, duration), state))
        return tuple(sorted(entries))


def project(schedule, graph, program, cost_model=None):
    assert schedule.rank_programs[0].rank == 0
    first = schedule.rank_programs[0]
    nodes = {}
    transfers = {}
    gpu_steps = {}
    for rank in schedule.rank_programs:
        if len(rank.proxy_transfers) != len(first.proxy_transfers) or len(rank.gpu_steps) != len(first.gpu_steps):
            raise ValueError('rank program lengths are asymmetric')
        for transfer, representative in zip(rank.proxy_transfers, first.proxy_transfers):
            transfers[transfer] = representative
        for step, representative in zip(rank.gpu_steps, first.gpu_steps):
            if len(step.operations) != len(representative.operations):
                raise ValueError('rank GPU payloads are asymmetric')
            gpu_steps[step.id] = representative.id
            nodes[f'{step.id}.entry'] = f'{representative.id}.entry'
            nodes[f'{step.id}.exit'] = f'{representative.id}.exit'
            for operation, rep_op in zip(step.operations, representative.operations):
                nodes[operation.id] = rep_op.id
        for suffix in ('kernel.setup', 'kernel.epilogue'):
            nodes[f'rank{rank.rank}.{suffix}'] = f'rank0.{suffix}'
    # Use explicit lifecycle metadata rather than attempting to parse the
    # algorithm-specific transfer IDs.
    for operation in graph.operations:
        if operation.id in nodes:
            continue
        transfer = (operation.id if operation.id in transfers else operation.metadata.get('transfer_op'))
        if transfer not in transfers or not operation.id.startswith(transfer):
            raise ValueError(f'unknown lifecycle node: {operation.id}')
        nodes[operation.id] = transfers[transfer] + operation.id[len(transfer):]
    if set(nodes) != set(graph.operation_map):
        raise ValueError('projection must account for every original node')

    epilogues = [graph.operation_map[f'rank{p.rank}.kernel.epilogue'] for p in schedule.rank_programs]
    epilogue_dependencies = {tuple(sorted(nodes[d] for d in op.deps)) for op in epilogues}
    final_sender = None
    if len(epilogue_dependencies) != 1:
        # Mixed cyclic RS / XOR AG has different "latest send per peer" sets.
        # Under component control, CE completion -> host publication -> sender
        # observation is the same fixed-delay path for every transfer. CE is
        # serialized, so these sender observations finish in CE order: waiting
        # for the final one implies every earlier one has completed.
        if cost_model is None:
            raise ValueError('asymmetric epilogue requires verified fixed sender delays')
        timing = EventSimulator(graph, cost_model, schedule.num_blocks)
        signatures = set()
        for rank in schedule.rank_programs:
            for transfer in rank.proxy_transfers:
                publication = graph.operation_map[f'{transfer}.sender_published']
                completion = graph.operation_map[f'{transfer}.send_completed']
                if publication.deps != (transfer,) or completion.deps != (publication.id,):
                    raise ValueError('sender-completion path is not a fixed delay from CE completion')
                signatures.add((timing._duration(publication), timing._duration(completion)))
        if len(signatures) != 1:
            raise ValueError('sender-completion delays vary across transfers')
        for rank, epilogue in zip(schedule.rank_programs, epilogues):
            if f'{rank.proxy_transfers[-1]}.send_completed' not in epilogue.deps:
                raise ValueError('epilogue does not wait for the final sender completion')
        final_sender = f'{first.proxy_transfers[-1]}.send_completed'

    def metadata(operation):
        result = dict(operation.metadata)
        for name in ('rank', 'owner_rank', 'src_rank', 'dst_rank'):
            if name in result:
                result[name] = 0
        for name in ('issue_op', 'event_op'):
            if name in result:
                result[name] = nodes[result[name]]
        if 'transfer_op' in result:
            result['transfer_op'] = transfers[result['transfer_op']]
        if 'gpu_step' in result:
            result['gpu_step'] = gpu_steps[result['gpu_step']]
        return result

    def operation(op):
        dependencies = tuple(nodes[d] for d in op.deps)
        if final_sender and op.metadata.get('control_kind') == 'kernel_epilogue':
            dependencies = tuple(d for d in dependencies if not d.endswith('.send_completed') or d == final_sender)
        return replace(op, id=nodes[op.id],
                       resource=None if op.resource is None else re.sub(r'^rank\d+\.', 'rank0.', op.resource),
                       deps=dependencies, metadata=metadata(op))

    representatives = {op.id: operation(op) for op in graph.operations if nodes[op.id] == op.id}
    membership = defaultdict(int)
    for op in graph.operations:
        folded = operation(op)
        rep = representatives[folded.id]
        # Dependency order has no timing meaning. Preserve the representative
        # order for GroupProgram's final SM predecessor convention.
        if replace(folded, deps=tuple(sorted(folded.deps))) != replace(rep, deps=tuple(sorted(rep.deps))):
            raise ValueError(f'asymmetric operation or dependency: {op.id} -> {folded.id}')
        membership[folded.id] += 1
    if set(membership.values()) != {schedule.nranks}:
        raise ValueError('each folded node must represent exactly NP original nodes')
    resources = {resource: order for resource, order in graph.resource_orders.items() if resource.startswith('rank0.')}
    reduced = ScheduleGraph(graph.name, tuple(representatives.values()), resources,
                            {**graph.metadata, 'representative_rank': 0,
                             'kernel_epilogues': ('rank0.kernel.epilogue',)})

    compiled = object.__new__(GroupProgram)
    compiled.remote = program.remote
    compiled.resource_limits = program.resource_limits
    compiled.priorities = {name: priority for name, priority in program.priorities.items()
                           if name in representatives or name.startswith('rank0.')}
    compiled.groups = [tuple(ChunkGroup(g.prefix, tuple(transfers[t] for t in g.received),
                                        tuple(nodes[d] for d in g.final_dependencies), g.scratch_bytes)
                             for g in program.groups[0])]
    compiled.credit_releases = {}
    for credit, released in program.credit_releases.items():
        key, value = nodes[credit], transfers[released]
        if key in compiled.credit_releases and compiled.credit_releases[key] != value:
            raise ValueError('asymmetric FIFO-credit release')
        compiled.credit_releases[key] = value
    return Projection(reduced, compiled, nodes, final_sender)

