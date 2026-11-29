"""How often the verdict rule says "beats baseline" on made up data.

AI (Claude Code) wrote this script. It produces the two tables in the README. All data is made
up from fixed random seeds. It reads config/model.yaml and nothing else, and it uses no
network, filings or database.

Two rules are counted on every dataset:

* current rule: the verdict returned by ladder.run_ladder.
* OLD RULE (point estimates only): the comparison the first version used to say "beats
  baseline", without the interval requirement. It is applied here to the same final test and
  the same kept levers as the current rule, so this is not a rerun of the first version, which
  also split the data differently.

Run from the repo root:  uv run python scripts/simulate_verdict.py
"""

import math
import multiprocessing as mp
import random
from datetime import date, timedelta

from markengine import ladder
from markengine.backtest import LabeledRound
from markengine.config import load_config

cfg = load_config()


def market_path(rng, monthly_sd):
    """A random walk shared by all companies, one value per month for 20 years."""
    level, out = 0.0, []
    for _ in range(12 * 20):
        level += rng.gauss(0, monthly_sd)
        out.append(level)
    return out


def data(seed, companies, step_sd, drift, market_sd):
    """Three SAFE rounds per company, same stage and sector. drift is log growth a year."""
    rng = random.Random(seed)
    out = []
    i = 0
    market = market_path(random.Random(seed + 10**6), market_sd) if market_sd else None

    def month(d):
        return (d.year - 2015) * 12 + d.month - 1

    for c in range(companies):
        d = date(2015, 1, 1) + timedelta(days=rng.randrange(900))
        v = 1e7
        for _ in range(3):
            i += 1
            out.append(LabeledRound(i, c, d, "safe", 1.0, v, "seed", "software"))
            gap = rng.randrange(250, 700)
            nd = d + timedelta(days=gap)
            shock = rng.gauss(0, step_sd) + drift * gap / 365.25
            if market:
                shock += market[month(nd)] - market[month(d)]
            v *= math.exp(shock)
            d = nd
    return out


def old_rule_says_beats(result):
    """OLD RULE: lower median error and a share within 25 percent that is not lower."""
    return ladder._improves_point(result.final.overall, result.baseline.overall)


def one(args):
    result = ladder.run_ladder(data(*args), cfg)
    if result.verdict == ladder.NO_VERDICT:
        return (0, 0, 0)
    return (1, int(old_rule_says_beats(result)), int(result.verdict == ladder.BEATS))


def run(label, seeds, companies, step_sd=0.6, drift=0.0, market_sd=0.0):
    jobs = [(s, companies, step_sd, drift, market_sd) for s in seeds]
    with mp.Pool() as pool:
        res = pool.map(one, jobs, chunksize=4)
    n = len(res)
    with_verdict = sum(x[0] for x in res)
    old = sum(x[1] for x in res)
    new = sum(x[2] for x in res)
    print(
        f"{label:<44} datasets {n:>4}  verdicts {with_verdict:>4}  "
        f"old rule {old:>4} ({old / n:5.1%})  current rule {new:>4} ({new / n:5.1%})",
        flush=True,
    )


def main():
    print("MADE UP DATA WITH NO TREND BUILT IN (every 'beats baseline' is false)")
    run("40 companies, seeds 0 to 399", range(400), 40)
    run("40 companies, seeds 1000 to 1999", range(1000, 2000), 40)
    run("100 companies", range(2000, 2500), 100)
    run("300 companies", range(3000, 3500), 300)
    run("40 companies, step 0.3", range(4000, 4500), 40, step_sd=0.3)
    run("40 companies, step 1.0", range(5000, 5500), 40, step_sd=1.0)
    run("40 companies, shared market swings", range(6000, 6500), 40, market_sd=0.06)
    run("300 companies, shared market swings", range(7000, 7500), 300, market_sd=0.06)
    print("MADE UP DATA WITH STEADY GROWTH BUILT IN (every miss is a miss), step 0.6")
    for drift in (0.1, 0.25, 0.5):
        for companies in (40, 100, 300):
            label = f"{math.expm1(drift):.0%} growth a year, {companies} companies"
            run(label, range(8000, 8300), companies, drift=drift)


if __name__ == "__main__":
    main()
