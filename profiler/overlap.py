"""Collect CE/reduction endpoints and infer progress rates from existing baselines."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import subprocess

from profiler.reduction import comma_ints


ROOT = Path(__file__).resolve().parents[1]
CE_SIZES = tuple(1 << power for power in range(17, 28))
BLOCKS = tuple(range(8, 25, 2))
SOURCES = tuple(range(2, 9))
KEYS = ('datatype', 'blocks', 'sources', 'reduction_bytes', 'ce_bytes', 'state', 'gpu')
METRICS = ('ce_start_us', 'ce_end_us', 'reduction_start_us', 'reduction_end_us',
           'ce_duration_us', 'reduction_duration_us', 'overlap_us',
           'ce_outside_us', 'reduction_outside_us', 'peer_only_overlap_us')
FIELDS = (*KEYS, 'samples', 'usable_samples', 'no_overlap_samples', 'invalid_state_samples', 'invalid_clock_samples',
          'nonpositive_progress_samples', 'status', 'ce_solo_us', 'reduction_solo_us',
          *METRICS, 'ce_outside_progress', 'reduction_outside_progress',
          'ce_rate_per_us', 'reduction_rate_per_us')


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def baseline_hashes(profile: Path) -> dict[str, str]:
    return {f'{family}/costs.csv': hashlib.sha256((profile/family/'costs.csv').read_bytes()).hexdigest()
            for family in ('ce_transfer', 'reduction')}


def baselines(profile: Path) -> tuple[dict, dict]:
    ce, reduction = {}, {}
    for row in read_csv(profile/'ce_transfer/costs.csv'):
        size = int(row['size_bytes'])
        key = (size, row['state'])
        if key in ce:
            raise ValueError(f'duplicate CE baseline: {key}')
        ce[key] = float(row['ce_duration_us'])
    for row in read_csv(profile/'reduction/costs.csv'):
        key = (row['datatype'], int(row['blocks']), int(row['sources']), int(row['reduction_bytes']))
        if key in reduction:
            raise ValueError(f'duplicate reduction baseline: {key}')
        reduction[key] = float(row['reduction_us'])
    if any(not math.isfinite(v) or v <= 0 for v in (*ce.values(), *reduction.values())):
        raise ValueError('standalone durations must be finite and positive')
    return ce, reduction


def grid(ce_sizes=CE_SIZES, blocks=BLOCKS, sources=SOURCES, states=('idle', 'busy')) -> list[dict]:
    return [dict(datatype='bfloat16', blocks=b, sources=n, reduction_bytes=size*ratio,
                 ce_bytes=size, state=state)
            for b in blocks for n in sources for size in ce_sizes for ratio in (1, 2) for state in states]


def check_coverage(coordinates: list[dict], ce: dict, reduction: dict) -> None:
    missing_ce = {(c['ce_bytes'], c['state']) for c in coordinates} - ce.keys()
    missing_reduction = {(c['datatype'], c['blocks'], c['sources'], c['reduction_bytes'])
                         for c in coordinates} - reduction.keys()
    if missing_ce or missing_reduction:
        raise ValueError(f'missing standalone baselines: CE={sorted(missing_ce)}, reduction={sorted(missing_reduction)}')


def interval_metrics(row: dict) -> dict:
    c0, c1, r0, r1 = (int(row[k]) for k in ('ce_start_ns', 'ce_end_ns', 'reduction_start_ns', 'reduction_end_ns'))
    if min(c0, r0) <= 0 or c1 <= c0 or r1 <= r0:
        raise ValueError('invalid operation timestamps')
    if row['state'] == 'busy':
        p0, p1, pp1, api = (int(row[k]) for k in ('predecessor_start_ns', 'predecessor_end_ns', 'peer_predecessor_end_ns', 'target_api_end_ns'))
        # CUPTI intervals for consecutive, same-stream copies can overlap.
        # Validate submission state and completion order, not disjoint intervals.
        if not (0 < p0 <= api < p1 <= c1 and p0 <= c0 and r0 >= max(p1, pp1)):
            return {'reason': 'invalid_state'}
    elif row['state'] != 'idle':
        raise ValueError('unknown CE state')
    overlap = max(0, min(c1, r1) - max(c0, r0))
    if not overlap:
        return {'reason': 'no_overlap'}
    origin = min(c0, r0)
    peer0, peer1 = int(row['peer_ce_start_ns']), int(row['peer_ce_end_ns'])
    peer_overlap = max(0, min(peer1, r1) - max(peer0, r0))
    common = max(0, min(c1, peer1, r1) - max(c0, peer0, r0))
    return dict(reason='usable', ce_start_us=(c0-origin)/1000, ce_end_us=(c1-origin)/1000,
                reduction_start_us=(r0-origin)/1000, reduction_end_us=(r1-origin)/1000,
                ce_duration_us=(c1-c0)/1000, reduction_duration_us=(r1-r0)/1000,
                overlap_us=overlap/1000, ce_outside_us=(c1-c0-overlap)/1000,
                reduction_outside_us=(r1-r0-overlap)/1000,
                peer_only_overlap_us=(peer_overlap-common)/1000)


def infer_rates(overlap_us: float, ce_outside_us: float, reduction_outside_us: float,
                ce_solo_us: float, reduction_solo_us: float) -> tuple[float, float]:
    values = (overlap_us, ce_solo_us, reduction_solo_us)
    if any(not math.isfinite(v) or v <= 0 for v in values) or min(ce_outside_us, reduction_outside_us) < 0:
        raise ValueError('invalid overlap or standalone duration')
    return ((1-ce_outside_us/ce_solo_us)/overlap_us,
            (1-reduction_outside_us/reduction_solo_us)/overlap_us)


def summarize(samples: Path, coordinates: list[dict], iterations: int, profile: Path) -> tuple[list[dict], dict]:
    ce, reduction = baselines(profile)
    check_coverage(coordinates, ce, reduction)
    expected = {tuple(str(c[k]) for k in KEYS[:-1]) + (str(gpu),) for c in coordinates for gpu in (0, 1)}
    grouped = defaultdict(list)
    seen = set()
    max_residual = 0.0
    max_accepted_residual = 0.0
    for row in read_csv(samples):
        key = tuple(row[k] for k in KEYS)
        sample = int(row['sample'])
        if key not in expected or not 0 <= sample < iterations or (key, sample) in seen:
            raise ValueError('unexpected or duplicate overlap sample coordinate')
        seen.add((key, sample))
        residual = float(row['clock_residual_ns'])
        if not math.isfinite(residual) or residual < 0:
            raise ValueError('invalid clock interpolation residual')
        max_residual = max(max_residual, residual)
        metrics = interval_metrics(row) if residual <= 1000 else {'reason': 'invalid_clock'}
        grouped[key].append(metrics)
        if metrics['reason'] == 'usable':
            max_accepted_residual = max(max_accepted_residual, residual)
    if grouped.keys() != expected or any(len(v) != iterations for v in grouped.values()):
        raise ValueError('incomplete overlap sample coverage')
    output = []
    reasons = Counter()
    for key in sorted(expected, key=lambda k: (int(k[1]), int(k[2]), int(k[4]), int(k[3]), k[5], int(k[6]))):
        result = dict(zip(KEYS, key))
        lc = ce[int(key[4]), key[5]]
        lr = reduction[key[0], int(key[1]), int(key[2]), int(key[3])]
        counts = Counter(item['reason'] for item in grouped[key])
        usable = [item for item in grouped[key] if item['reason'] == 'usable']
        result.update(samples=iterations, usable_samples=len(usable), no_overlap_samples=counts['no_overlap'],
                      invalid_state_samples=counts['invalid_state'], ce_solo_us=lc, reduction_solo_us=lr,
                      invalid_clock_samples=counts['invalid_clock'],
                      nonpositive_progress_samples=0, status='no_usable_samples',
                      ce_outside_progress='', reduction_outside_progress='',
                      ce_rate_per_us='', reduction_rate_per_us='')
        result.update({field: '' for field in METRICS})
        if usable:
            for field in METRICS:
                result[field] = sum(item[field] for item in usable)/len(usable)
            # Keep every usable timeline in the aggregate, including noisy
            # negative per-sample progress. Filtering those would bias the rates.
            result['nonpositive_progress_samples'] = sum(min(infer_rates(
                item['overlap_us'], item['ce_outside_us'], item['reduction_outside_us'], lc, lr)) <= 0 for item in usable)
            rc, rr = infer_rates(result['overlap_us'], result['ce_outside_us'], result['reduction_outside_us'], lc, lr)
            result.update(ce_outside_progress=result['ce_outside_us']/lc,
                          reduction_outside_progress=result['reduction_outside_us']/lr)
            result['status'] = 'ok' if min(rc, rr) > 0 else 'nonpositive_progress'
            if result['status'] == 'ok':
                result.update(ce_rate_per_us=rc, reduction_rate_per_us=rr)
        reasons[result['status']] += 1
        output.append(result)
    return output, dict(rows=len(output), configurations=len(coordinates), samples=len(seen),
                        statuses=dict(reasons), max_clock_interpolation_residual_ns=max_residual,
                        max_accepted_clock_interpolation_residual_ns=max_accepted_residual,
                        no_overlap_samples=sum(r['no_overlap_samples'] for r in output),
                        invalid_state_samples=sum(r['invalid_state_samples'] for r in output),
                        invalid_clock_samples=sum(r['invalid_clock_samples'] for r in output))


def collect(profile: Path, work: Path, command: list[str], env: dict[str, str]) -> dict:
    def select(key, allowed, *, restrict=True):
        values = comma_ints(env[key]) if env.get(key) else allowed
        if len(set(values)) != len(values) or (restrict and not set(values) <= set(allowed)):
            raise ValueError(f"invalid {key}: {values}")
        return values

    ce_sizes = select("OVERLAP_CE_SIZES", CE_SIZES, restrict=False)
    blocks = select("SM_LIST", BLOCKS)
    sources = select("NSRCS_LIST", SOURCES)
    warmups = int(env.get("OVERLAP_WARMUPS", 5))
    iterations = int(env.get("OVERLAP_ITERATIONS", 30))
    if warmups < 3 or iterations < 4:
        raise ValueError("overlap requires at least three warmups and four timed iterations")
    coordinates = grid(ce_sizes, blocks, sources)
    ce, reduction = baselines(profile)
    check_coverage(coordinates, ce, reduction)
    root = profile / "overlap"
    root.mkdir()
    manifest = work / "overlap.tsv"
    samples = work / "overlap_samples.csv"
    with manifest.open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(('blocks', 'sources', 'reduction_bytes', 'ce_bytes', 'state', 'warmups', 'iterations'))
        for c in coordinates:
            writer.writerow((c['blocks'], c['sources'], c['reduction_bytes'], c['ce_bytes'], c['state'], warmups, iterations))
    command = [*command, "overlap", "--manifest", str(manifest), "--output", str(samples)]
    print(f'overlap: {len(coordinates)} configurations, two GPUs, {iterations} timed samples each', flush=True)
    subprocess.run(command, env=env, cwd=ROOT, check=True, timeout=3600)
    rows, checks = summarize(samples, coordinates, iterations, profile)
    with (root/'costs.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'overlap: {checks}', flush=True)
    return dict(baseline_sha256=baseline_hashes(profile), direction="bidirectional",
                threads=512, predecessor_bytes=64 << 20, warmups=warmups, iterations=iterations)
