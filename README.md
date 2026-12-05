# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TUHIN729/undervisited-radar-roblox-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/TUHIN729/undervisited-radar-roblox-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one snapshot of Roblox game records and writes a ranked shortlist of the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days. Built for make.fun's ["Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty ($500 pot).

## Run

The grader runs `python3 main.py` (Python 3.13, standard library only). The program reads the snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

Locally:

```sh
python3 main.py <snapshot.json> <answer.json>
```

## How it works

1. **Robust trend.** Each game's 14 daily visit counts are fitted with a Theil–Sen log-linear trend (median pairwise slope, median-anchored level), so one-day spikes cannot drag the trend. An explicit end-spike check drops the last 3 days when a flat baseline jumps there — a spike that fades within days, not growth.
2. **30-day projection.** The recent level is grown at the measured slope, damped by a quality-dependent persistence factor: favorites share and session length are the staying-power proxies. Young launches (7 days or fewer) get a capped growth allowance and their level is the mean of the days seen, never extrapolated from a 2-point slope.
3. **Breakout probability.** Projected 30-day visits divided by the headroom to 100,000 (`coverage`), plus level, noise, quality, age, amount of data and the week's platform drift (established games' totals), feed a small logistic model fitted on the 12 public practice snapshots.
4. **List length by expected score.** The number of picks maximises the expected nDCG under a Poisson model of how many games break out, mixed with the chance the week is dead. A dead-looking week — almost no established game clears the bar — gets the empty list, the only passing answer there; a viral week fills all 10 slots. Quiet weeks get short, confident lists, because extra picks dilute the score.

## Local validation

Scored with the kit's checker (`examples/reference/checker/pack/main.ts`) on all 13 public examples: **12 of 13 pass** (mean practice score 0.71). The example scores 1.0; all three no-breakout weeks score 1.0 (empty list); the viral weeks score 0.65–0.79. The one miss is practice snapshot p01 (0.23): a quiet 2-breakout week where one breakout is a declining 3-day-old launch — a lottery ticket no snapshot signal catches. Runtime is about 60–90 ms per snapshot, far under the 2-second cap, and repeated runs are byte-identical.

## Files

- `main.py` — the entrypoint (pure Python 3.13 standard library, deterministic)
- `LICENSE` — MIT
