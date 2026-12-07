"""Admissible bounds for full execution completion."""
from __future__ import annotations

import math
from ..schema import OpKind
from ..protocol import PROXY_EVENT_SLOTS
from ..pipeline import Pipeline
from .events import EventSimulator


class ServiceCompletionBound:
    """A relaxation with the fastest possible CE and reduction rates.

    Copies can issue immediately, without publication, API or credit waits.
    Reduction groups use their fastest solo/concurrent rate, independently of
    CE, and pay no GPU step overhead. The resulting arrivals and scalar grouping
    DP are optimistic bounds only; actual transitions always use EventSimulator.
    """

    def __init__(self, schedule: Pipeline, simulator: EventSimulator,
                 chunk_count: int, remote: int):
        self.remote = remote
        self.model = simulator.model
        self.transfers = schedule.rank_programs[0].proxy_transfers
        self.ce_rates = {}
        self.reduction_us = []
        model = self.model
        sm = schedule.num_blocks
        steps = [step for step in schedule.rank_programs[0].gpu_steps if step.operations]
        assert len(steps) == chunk_count
        reduction_sizes = {simulator.operations[step.operations[0].id].size_bytes for step in steps}
        ce_sizes = {simulator.operations[transfer_id].size_bytes for transfer_id in self.transfers}
        for transfer_id in self.transfers:
            size = simulator.operations[transfer_id].size_bytes
            for state in ("idle", "busy"):
                solo = model.transfer_us(size, state=state)
                rates = [rate.ce_per_us
                         for (blocks, sources, ce_bytes, reduction_bytes, ce_state), rate in model.overlap.rates.items()
                         if blocks == sm and ce_bytes == size and ce_state == state
                         and reduction_bytes in reduction_sizes and sources <= remote + 1]
                self.ce_rates[(transfer_id, state)] = max([1 / solo if solo else math.inf, *rates])
        for step in steps:
            size = simulator.operations[step.operations[0].id].size_bytes
            durations = {}
            for group in range(1, remote + 1):
                solo = model.reduction_us(size, sources=group+1, sm_allocation=sm)
                rates = [rate.reduction_per_us
                         for (blocks, sources, ce_bytes, reduction_bytes, _), rate in model.overlap.rates.items()
                         if blocks == sm and sources == group+1 and reduction_bytes == size
                         and ce_bytes in ce_sizes]
                durations[group] = 1 / max([1 / solo if solo else math.inf, *rates])
            self.reduction_us.append(durations)

    def __call__(self, state) -> float:
        simulator = state.simulator
        ce_end = simulator.time
        arrivals = []
        for transfer_id in self.transfers:
            operation = simulator.operations[transfer_id]
            completed = simulator.trace.get(transfer_id)
            if completed is not None:
                end = completed.finish_us
            else:
                active = simulator.active.get(transfer_id)
                remaining = active.remaining if active is not None else 1.0
                issue = simulator._issue_times(operation)
                if active is not None:
                    states = ("busy" if active.busy else "idle",)
                elif issue is not None and issue[0] <= simulator.time:
                    states = ("busy" if simulator._busy_at_return(operation) else "idle",)
                else:
                    states = ("idle", "busy")
                ce_end += remaining / max(self.ce_rates[(transfer_id, state)] for state in states)
                end = ce_end
            receive = simulator.trace.get(f"{transfer_id}.recv_completed")
            if receive is not None:
                arrival = receive.finish_us
            else:
                notification = simulator.active.get(f"{transfer_id}.recv_completed")
                arrival = (simulator.time + notification.remaining * notification.solo_us
                           if notification is not None else
                           end + self.model.transfer_recv_completion_us(operation.size_bytes))
            arrivals.append(arrival)
        finish = simulator.time
        for chunk, groups in enumerate(state.groups):
            consumed = sum(groups)
            if consumed == self.remote:
                continue
            best = {consumed: finish}
            for start in range(consumed, self.remote):
                for group in range(1, self.remote - start + 1):
                    end = start + group
                    ready = arrivals[chunk * self.remote + end - 1]
                    candidate = max(best[start], ready) + self.reduction_us[chunk][group]
                    best[end] = min(best.get(end, math.inf), candidate)
            finish = best[self.remote]
        last = self.transfers[-1]
        # Kernel exit waits for the final sender completion even in RS-only.
        last_end = simulator.trace[last].finish_us if last in simulator.trace else ce_end
        sender_end = last_end + self.model.transfer_sender_completion_us(simulator.operations[last].size_bytes)
        return max(finish, sender_end, simulator.time)


class CompletionBound(ServiceCompletionBound):
    """Optimistic RS completion times feed the real AllGather dependency DAG.

For every possible continuation, each optimistic RS arrival is no later than
the actual arrival. A scalar minimization over all remaining groupings gives
lower bounds on every remaining chunk's final reduction. Those are injected
at the pending final-group exits. The fixed tail DAG is then evaluated using
fastest possible CE rates, exact residual control service, and relaxed receive
credits. Max/add dependency propagation preserves lower bounds. Early CUDA
dispatch is represented explicitly rather than waiting for API return.
"""

    def __init__(self, schedule, simulator, chunk_count, remote):
        super().__init__(schedule,simulator,chunk_count,remote)
        self.chunk_count = chunk_count
        self.rs_count = chunk_count*remote
        # Read actual prefixes rather than relying on template naming.
        self.prefixes = tuple(step.id[:-1] for step in schedule.rank_programs[0].gpu_steps if step.operations)
        self.epilogue = 'rank0.kernel.epilogue'
        self.enabled = schedule.metadata['template'].startswith('pairwise_rs_')
        if self.enabled and simulator.graph.metadata.get('representative_rank') != 0:
            raise ValueError('dependency bound requires verified representative-rank symmetry')
        self.dispatch_offsets = {name:self.model.transfer_dispatch_delay_us(simulator.operations[name].size_bytes)
                                 for name in self.transfers}
        self.busy_certificates = []

    def certify_busy_prefix(self, simulator):
        """Certify busy API returns in an initially published, uniform CE queue.

Let a be API time, e event time, delta=max(0,a+dispatch_offset),
h the CE-to-host publication delay, and D the event-slot count. Choose
1<=L<D with delta<=(L+1)a+Le. Unrolling L issue dependencies bounds
API-return(q) by max(issue_start(q-L)+(L+1)a+Le,
                    CE_start(q-L)+h+La+(L-1)e).
If transfer q-L's fastest possible service exceeds both differences
from CE_start(q-L), it cannot finish before API-return(q). Its dispatch
is already ready then, so either it or an earlier serialized copy is busy.
All receiver-credit dependencies stop the certificate's usable prefix.
"""
        sim = simulator
        uniform = None
        common_publish = None
        prefix = []
        for index,name in enumerate(self.transfers[:self.rs_count]):
            op = sim.operations[name]
            issue = sim.operations[name+'.issue']
            event = sim.operations[name+'.event']
            ready = sim.operations[name+'.sender_ready']
            publish = sim.operations[name+'.sender_published']
            if len(ready.deps) != 1:
                break
            common_publish = ready.deps[0] if common_publish is None else common_publish
            if ready.deps != (common_publish,):
                break
            a,e,h,r = (sim._duration(x) for x in (issue,event,publish,ready))
            offset = self.dispatch_offsets[name]
            signature = (a,e,h,r,offset)
            uniform = signature if uniform is None else uniform
            if signature != uniform or a <= 0:
                break
            expected = {common_publish,ready.id}
            if index:
                expected.add(prefix[-1]+'.event')
            if index >= PROXY_EVENT_SLOTS:
                expected.add(prefix[index-PROXY_EVENT_SLOTS]+'.sender_published')
            if set(issue.deps) != expected or event.deps != (issue.id,) or publish.deps != (name,):
                break
            if set(op.deps) != {issue.id,*([prefix[-1]] if prefix else [])}:
                break
            prefix.append(name)
        if not prefix:
            return
        a,e,h,_,offset = uniform
        delta = max(0.,a+offset)
        for index,name in enumerate(prefix):
            for lag in range(1,min(index,PROXY_EVENT_SLOTS-1)+1):
                if delta+1e-9 >= (lag+1)*a+lag*e:
                    continue
                prior = prefix[index-lag]
                fastest = 1/max(self.ce_rates[prior,'idle'],self.ce_rates[prior,'busy'])
                threshold = max((lag+1)*a+lag*e-delta,h+lag*a+(lag-1)*e)
                # Strict slack avoids relying on equality at a completion event.
                if fastest > threshold+1e-9:
                    self.busy_certificates.append({'transfer':name,'witness':prior,
                        'lag':lag,'minimum_service_us':fastest,'threshold_us':threshold})
                    self.ce_rates[name,'idle'] = self.ce_rates[name,'busy']
                    break

    def service(self, sim, transfer):
        active = sim.active.get(transfer)
        issue = sim._issue_times(sim.operations[transfer])
        if active is not None:
            states = ('busy' if active.busy else 'idle',)
        elif issue is not None and issue[0] <= sim.time:
            states = ('busy' if sim._busy_at_return(sim.operations[transfer]) else 'idle',)
        else:
            states = ('idle','busy')
        return (active.remaining if active else 1.) / max(self.ce_rates[transfer,s] for s in states)

    def __call__(self, state, *, next_group=None):
        if not self.enabled:
            return super().__call__(state)
        sim = state.simulator
        now = sim.time
        arrivals = []
        ce_end = now
        ends = {}
        for name in self.transfers[:self.rs_count]:
            completed = sim.trace.get(name)
            if completed is not None:
                end = completed.finish_us
            else:
                end = ce_end + self.service(sim,name)
                ce_end = end
            ends[name] = end
            receive = name+'.recv_completed'
            if receive in sim.trace:
                arrival = sim.trace[receive].finish_us
            elif receive in sim.active:
                active = sim.active[receive]
                arrival = now + active.remaining*active.solo_us
            else:
                arrival = end+self.model.transfer_recv_completion_us(sim.operations[name].size_bytes)
            arrivals.append(arrival)
        finish = now
        for chunk,groups in enumerate(state.groups):
            consumed = sum(groups)
            if consumed == self.remote:
                continue
            if next_group is not None and chunk == next_group[0]:
                group = next_group[1]
                assert consumed+group <= self.remote
                consumed += group
                finish = max(finish,arrivals[chunk*self.remote+consumed-1])+self.reduction_us[chunk][group]
            best = {consumed:finish}
            for start in range(consumed,self.remote):
                for group in range(1,self.remote-start+1):
                    end = start+group
                    candidate = max(best[start],arrivals[chunk*self.remote+end-1])+self.reduction_us[chunk][group]
                    best[end] = min(best.get(end,float('inf')),candidate)
            finish = best[self.remote]
            name = f'{self.prefixes[chunk]}{len(groups)}.exit'
            assert name in sim.pending, name
            ends[name] = finish

        def completion(name):
            if name in sim.trace:
                return sim.trace[name].finish_us
            if name in ends:
                return ends[name]
            op = sim.operations[name]
            active = sim.active.get(name)
            if active is not None:
                value = now + (self.service(sim,name) if op.kind is OpKind.TRANSFER
                               else active.remaining*active.solo_us)
            elif op.metadata.get('control_kind') == 'transfer_receiver_credit':
                value = now  # Drop grouping-dependent buffer releases only in the lower bound.
            elif op.kind is OpKind.TRANSFER:
                issue = op.metadata['issue_op']
                issue_end = completion(issue)
                issue_start = (sim.starts[issue] if issue in sim.starts else
                               issue_end-sim._duration(sim.operations[issue]))
                dispatch = max(issue_start,issue_end+self.dispatch_offsets[name])
                ready = max((completion(dep) for dep in op.deps if dep != issue),default=now)
                value = max(now,ready,dispatch)+self.service(sim,name)
            else:
                assert op.kind is not OpKind.REDUCTION, name
                value = max(now,max((completion(dep) for dep in op.deps),default=now))+sim._duration(op)
            ends[name] = value
            return value
        # The simulator drains all operations. Any required completion is a
        # lower bound on that drain; the epilogue includes receiver and sender tails.
        return max(finish,completion(self.epilogue),now)


class BusyCompletionBound(CompletionBound):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.certify_busy_prefix(args[1])
