"""Open-loop load: requests arrive on their own Poisson clock, whether or not the server keeps up.

Closed-loop testers (N fake users, each waits for its answer before sending the next) slow down when
the server slows down, so the queue never grows and p95 looks fine. Real drivers do not wait for each
other. Here every arrival time is drawn first, then each request is fired at its time.

Everything that decides a number lives here and is unit-tested: percentiles, goodput, knee.
"""
from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Callable

from .client import Result, complete


def arrivals(rate: float, n: int, seed: int = 0, burstiness: float = 1.0) -> list[float]:
    """n arrival offsets (seconds from start) with mean rate `rate` req/s.

    burstiness = 1.0 gives Poisson (exponential gaps). < 1 is burstier, > 1 more regular: gaps are
    Gamma(shape=burstiness, scale=1/(rate*burstiness)), the same convention as `vllm bench serve`.
    """
    if rate <= 0 or n <= 0:
        raise ValueError("rate and n must be positive")
    rnd = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rnd.gammavariate(burstiness, 1.0 / (rate * burstiness))
        out.append(t)
    # Rescale so the n-th arrival lands exactly at n / rate. A short Poisson run can by chance spread 30-50 %
    # wider or narrower than its nominal rate; with one seed reused at every level that bias would shift the
    # whole curve. Rescaling keeps the burst pattern and makes the offered rate the rate you asked for.
    k = (n / rate) / out[-1]
    return [x * k for x in out]


def pct(xs: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100). Small samples: p95 of 20 values is the 19th smallest."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(1, math.ceil(p / 100 * len(xs)))
    return xs[k - 1]


def summarize(results: list[Result], wall_s: float, slo_ttft: float, slo_itl: float, offered_rps: float | None = None) -> dict:
    """offered_rps: the rate the load generator was asked for. A level is `stable` when the server finished the
    requests about as fast as they arrived (>= 90 %). Below that the queue was still growing when the run ended,
    and a short run's p95 understates what a longer run would show: such a level cannot be the knee."""
    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok]
    itl_mean = [sum(r.itl) / len(r.itl) for r in ok if r.itl]
    good = [r for r in ok if r.ttft <= slo_ttft and (not r.itl or sum(r.itl) / len(r.itl) <= slo_itl)]
    tokens = sum(r.n_out for r in ok)
    return {
        "n": len(results), "n_ok": len(ok), "n_err": len(results) - len(ok),
        "errors": sorted({r.error for r in results if r.error})[:5],
        "wall_s": round(wall_s, 3),
        "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95), "ttft_max_s": max(ttft) if ttft else None,
        "itl_p50_s": pct(itl_mean, 50), "itl_p95_s": pct(itl_mean, 95),
        "throughput_tok_s": tokens / wall_s if wall_s > 0 else None,
        "achieved_rps": len(ok) / wall_s if wall_s > 0 else None,
        "goodput_rps": len(good) / wall_s if wall_s > 0 else None,
        "slo_ok_frac": len(good) / len(results) if results else None,
        "offered_rps": offered_rps,
        "stable": None if not offered_rps or wall_s <= 0 else len(results) / wall_s >= 0.9 * offered_rps * _drain_allowance(results, wall_s),
    }


def _drain_allowance(results: list[Result], wall_s: float) -> float:
    """A stable run still ends with one request in service after the last arrival: allow that much drain."""
    ok = [r.e2e for r in results if r.ok and r.e2e]
    if not ok:
        return 1.0
    typical = sorted(ok)[len(ok) // 2]
    return max(0.5, (wall_s - typical) / wall_s)


def knee(points: list[dict], slo_ttft: float, key: str = "ttft_p95_s", slo_itl: float | None = None) -> float | None:
    """Highest offered rate meeting the latency SLO(s) with a stable queue, stopping at the first miss.

    When ``slo_itl`` is provided, the point must also have p95 per-request mean ITL at or below it.
    Later lucky points past a miss do not count. None when even the lowest point misses.
    """
    best = None
    for p in sorted(points, key=lambda p: p["rate"]):
        v = p.get(key)
        itl = p.get("itl_p95_s")
        if (v is None or p.get("n_err", 0) > 0 or v > slo_ttft or p.get("stable") is False
                or (slo_itl is not None and (itl is None or itl > slo_itl))):
            break
        best = p["rate"]
    return best


async def run_open_loop(url: str, make_payload: Callable[[int], dict], rate: float, n: int, seed: int = 0,
                        burstiness: float = 1.0, timeout: float = 300.0) -> tuple[list[Result], float]:
    """Fire n requests at Poisson times; returns (results in arrival order, wall seconds)."""
    offs = arrivals(rate, n, seed, burstiness)
    t0 = time.perf_counter()

    async def one(i: int, at: float) -> Result:
        delay = t0 + at - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        return await complete(url, make_payload(i), timeout)

    results = await asyncio.gather(*(one(i, at) for i, at in enumerate(offs)))
    return list(results), time.perf_counter() - t0
