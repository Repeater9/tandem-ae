"""Scoped receive-credit assumption; executable plans retain all runtime checks."""
from dataclasses import replace
from ..schema import ScheduleGraph

TEMPLATE = 'pairwise_rs_recursive_doubling_ag'
ASSUMPTION = ('Symmetric model: receive credits are immediately available only '
              'for recursive-doubling AllGather transfers in pairwise RS + '
              'recursive-doubling AG; all other receive credits remain modeled. '
              'Executor credit checks remain enabled.')

def relax(schedule, graph):
    if schedule.metadata.get('template') != TEMPLATE:
        return graph
    removed = {op.id for op in graph.operations
               if op.metadata.get('control_kind') == 'transfer_receiver_credit'
               and op.metadata.get('transfer_op', '').startswith('recursive_doubling.ag.')}
    if not removed:
        return graph
    assert all(graph.operation_map[name].resource is None for name in removed)
    operations = tuple(replace(op, deps=tuple(d for d in op.deps if d not in removed))
                       if any(d in removed for d in op.deps) else op
                       for op in graph.operations if op.id not in removed)
    return ScheduleGraph(graph.name, operations, graph.resource_orders,
                         {**graph.metadata, 'ag_receive_availability': True})

