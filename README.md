# markengine

Estimates what an early stage private company might be worth, with a range and a data quality
grade, from public SEC Form D filings and priced rounds you enter with a source link. A backtest
tests whether the model predicts a company's next round better than "next round equals last
round".

> * **Who did what:** the idea, the original formulas and the main rules are mine. AI wrote the
>   code. The first version was built by an automated AI process from a written plan.
> * **Valuation accuracy is unproven.** There is no real labeled data, so there is **no verdict**.
>   Do not use a mark from this code for any decision.
> * **Key inputs are placeholder assumptions**, not fitted or measured: `sigma_by_stage`,
>   `sigma_default`, `drift_shrink_years` and the Form D `sold_fraction` buckets in
>   `config/model.yaml`. They are not the only unfitted choices: see "Other unfitted choices".
> * Even a "beats baseline" verdict can be wrong. See the limits below.

## Data

* SEC Form D filings from EDGAR, fetched under the SEC fair access rules.
* `labeled_rounds.csv`, which you fill yourself. None ships with the repo.
* Test fixtures in `tests/fixtures` are edited copies of real public SEC filings, with some
  lists trimmed. Removed or blanked: related persons, phone numbers, street addresses, cities,
  zip codes, signer names and titles, free text clarification, compensation and financial
  interest fields, the Form D totals of proceeds used for payments to officers, directors and
  promoters, and part of one amendment note that referred to a company officer. Company names,
  states and other offering details are kept. One more file is made up and marked SYNTHETIC.
  Synthetic rows are refused by the loader and never feed a reported result.

It does not scrape other sites.

## Setup and run

```
uv sync
export SEC_USER_AGENT="Your Name you@example.com"   # required for any SEC fetch
uv run pytest && uv run ruff check
```

`requirements.txt` is exported from `uv.lock` if you do not use uv. See `.env.example` for
the one variable. SEC access uses a declared User Agent, at most 5 requests per second,
exponential backoff on 429 and 403, and an on disk cache.

## The model

```
V_t = V0 * (I_t / I_0) * (1 + a * s_t)
range = V_t * exp(+/- z * sigma * sqrt(width_months / 12))
```

* V0 is the last round value. For a priced round it is pre money plus the amount raised. For
  a SAFE it is the cap (config `baseline_value_basis`).
* I is a stage and sector drift index fitted from consecutive labeled rounds, shrunk from
  global to stage to stage and sector. Values inferred from Form D are not used to fit it, even
  though the original design called for them.
* s is a signal score clamped to [-1, 1] and a is a small cap (default 0.10). Only a null
  signal ships, so this lever never changes a mark.
* sigma is the annual log volatility by stage, z is 1.2816 for an 80 percent range.
* `width_months` depends on the range widening lever. **That lever is off by default, so
  `width_months` is a fixed 12 and the range does not widen as a round gets older.** With the
  lever on it is the months since the last round.
* Grade A to D comes from data quality (disclosed price, inferred from Form D, unknown) and
  months since the last round.
* A shutdown or an acquisition (with a price) overrides the model mark. A new entered round
  becomes the new V0. A Form D never replaces an entered price (see below).
* SAFE position value is `I * max(1, V / C)`. In this formula `I` is the amount invested, not
  the drift index `I_t` above. `V` is the company mark, used as a stand in for the next priced
  round's pre money value, and `C` is the cap. See the limit on this formula below.
* Form D shows amount sold and investor count, not valuation. The inferred post money is
  amount sold divided by a typical sold fraction for the round size bucket
  (`inference.buckets` in `config/model.yaml`). Inferred marks get a lower grade.

All levers are off in `config/model.yaml`. Turn one on only after a backtest report from
`markengine backtest --model engine` keeps it and you understand the limits below.

### Other unfitted choices

Many other settings were picked by judgement and not fitted. Those in `config/model.yaml` are
marked CHOSEN there: the baseline value basis, signal cap, range level, minimum months, grade
thresholds and quality offsets, backtest split, minimum test size and the size bucket limits.
Others are written into the code, for example the 25 percent hit threshold, the 95 percent
bootstrap interval, the number of resamples and the name matching threshold.

## Rules for using filings

* A mark dated on some day uses only Form D filings **filed on or before that day**, including
  amendments. A filing fetched only to complete an amendment chain has no filing date and
  counts once the amendment naming it is public.
* A Form D offering gets an inferred equity value only if equity is among the securities
  offered. Debt only and option only offerings get none.
* **Equity and debt in one offering:** the code still divides the **whole amount sold** by the
  sold fraction. That amount may include debt, so the inferred value can be distorted. The
  filing is flagged `mixed_security_types` in the rounds listing and in `other_sources`. When
  that filing is the basis of a mark, **the mark carries a warning in its `notes`**, which the
  position and simulation results repeat. There is no warning when an entered price is the
  basis or a company event overrides the model. The value, range and grade are not adjusted.
  Archived marks do not store notes, so the warning is not in the archive.

## Which source wins

* **A price you entered is always the basis of the mark.** A Form D shows an amount sold, not a
  valuation, and cannot say whether it is the same raise, a small top up or a new round. So it
  never replaces an entered price, however new or large it is.
* **Form D is used only for a company with no entered price** on that date. Then the newest
  usable filing is the basis.
* **Other sources shown.** When a mark has a round or filing as its basis, `other_sources` on the
  mark result lists these, with date, amount, value (empty if none can be inferred) and flags:
  every other Form D round with a first sale date on or before the mark date, from filings public
  by then, and, when an entered price is the basis, any other entered round with the same date as
  the basis. Older entered rounds are not included, and neither are company events or filings
  without a first sale date on or before the mark date. A mark that rests only on a company event
  has an empty `other_sources`. A note says so when a filing is newer than your price.
* **The cost of this rule:** if there really was a new priced round and only the filing is in the
  database, the mark stays at your older price until you enter the new one with a source.

## Testing

Tests cover parsing of the sample filings, rate limiting and caching, no future rounds in a
prediction, the selection and final test split, point in time Form D use, the equity rule,
the append only archive, and API and MCP agreement on synthetic rows. They do **not** show
that any valuation is accurate or that the placeholder numbers are sensible.

The backtest splits scored rounds by date into three parts: training, selection (levers are
kept or dropped here) and a final test (the verdict comes only from here).

The verdict rule is fixed in code. **"beats baseline" needs all of these on the final test:**

1. at least `min_test_n` predictions,
2. a lower median absolute log error, and a share within 25 percent that is not lower,
3. the whole 95 percent bootstrap interval for the error change below zero. Whole companies are
   resampled, because two rounds of one company are not independent evidence.

If 2 holds and 3 does not, the verdict is "not shown to beat baseline". If 2 fails it is "does
not beat baseline". With too few predictions it is "no verdict".

## Results

**No verdict.** No real labeled dataset has been supplied, so there are no accuracy numbers.

### On made up data, "beats baseline" can appear by chance and gains can be missed

Measured on made up data, comparing this rule with the earlier one that used point estimates
only. Each company has 3 rounds, 250 to 699 days apart, all SAFE, same stage and sector. Values
move in log terms by a normal step (standard deviation 0.6 unless said), plus any growth built in.

`scripts/simulate_verdict.py`, written by AI, produces both tables from fixed seeds:

```
uv run python scripts/simulate_verdict.py
```

It runs in parallel. On one laptop it took about three and a half minutes, or about half an hour
of processor time.

The "earlier rule" columns apply only the old point comparison, to the same final test and kept
levers as the current rule. They are not a rerun of the first version, which also split the data
differently. Shared market swings are a monthly random step (standard deviation 0.06) added to
every company.

**Made up data with no trend built in, so every "beats baseline" is false:**

| Made up data | Datasets | Earlier rule | This rule |
| --- | --- | --- | --- |
| 40 companies, seeds 0 to 399 | 400 | 37 | 0 |
| 40 companies, seeds 1000 to 1999 | 1000 | 130 | 0 |
| 100 companies | 500 | 48 | 0 |
| 300 companies | 500 | 45 | 0 |
| 40 companies, step 0.3 | 500 | 72 | 0 |
| 40 companies, step 1.0 | 500 | 45 | 1 |
| 40 companies, shared market swings | 500 | 57 | 1 |
| 300 companies, shared market swings | 500 | 61 | 12 |

**Zeros here do not mean false results are impossible.** With shared market swings and many
companies, this rule still said "beats baseline" 12 times in 500. Resampling companies cannot
account for something that moves them all together, and real data has that.

**Made up data with steady growth built in, so every miss is a miss (300 datasets each):**

| Growth built in, a year | Companies | Earlier rule found it | This rule found it |
| --- | --- | --- | --- |
| 11% | 40 / 100 / 300 | 12% / 12% / 19% | 0.3% / 0.3% / 0.7% |
| 28% | 40 / 100 / 300 | 27% / 41% / 56% | 3% / 9% / 31% |
| 65% | 40 / 100 / 300 | 72% / 85% / 99% | 29% / 73% / 99% |

**On this made up data the rule misses most modest built in gains**, especially with few
companies. "Not shown to
beat baseline" does not mean the model is no better. These are simple made up settings. The rates
on real data are unknown.

## What did not work

* **Form C cannot supply valuations.** No field carries one. See `docs/FORM_C_FEASIBILITY.md`.
* **The first version chose its settings on the same rounds it reported.** Now split in three.
* **The first verdict rule compared point estimates only** and often called chance a win (above).
* **A newer Form D used to replace an entered price**, even a tiny unrelated filing.
* **The first version could use later information in a past dated mark**, from filings or
  amendments filed after that day.
* **The first version gave debt only offerings an equity value.**

Everything after the first item was found in an AI review and fixed, with tests.

## Limits, read these before using a number

* Valuation accuracy is unproven. Until a final test with enough rounds says "beats baseline",
  assume the engine is no better than "next round equals last round".
* The placeholder numbers listed at the top drive the ranges and the inferred valuations.
* A filing that offers equity and debt together is valued on the whole amount sold, which may
  include debt. The inferred value can be distorted. The mark warns about it but does not
  correct it, and the grade is not lowered.
* The verdict can still be wrong in both directions. Read the interval, not only the verdict.
* Between Form D filings alone, the newest usable one is the basis, even if it is a small top up
  of an earlier raise. Check `other_sources`.
* An entered price can be out of date. Read the notes.
* The final test is only clean once. Changing the model after seeing it and rerunning turns it
  into another selection set.
* Labeled rounds and company events are filtered by round date and event date, not by the day
  they became public. A past dated mark can still use a price nobody knew yet.
* Company names and links between records reflect the latest ingested data.
* Form D has no valuation field and no SAFE flag. Instrument detection is a pattern match
  on free text and defaults to unknown. Many filings report zero sold, and those are not
  usable as rounds. Funds and other non operating issuers are never marked.
* A Form D mark is inferred and carries at most grade B.
* The index range on the API uses stage sigma, which is a placeholder.
* Simulation paths ignore future rounds, shutdowns and acquisitions.
* Position totals sum position bounds. That is a wide bound, not a confidence interval.
* While the mark is above zero, the SAFE formula never gives less than the amount invested,
  even when a company is acquired for a very low price. It does not model payout terms, so it
  can overstate the SAFE's value. A shutdown gives zero.

## Ingest SEC data

```
uv run markengine ingest formd --since 2026-11-06
uv run markengine report formd-split --date 2026-11-06
```

Related persons, street addresses and signer names are never read, so they cannot reach the
database.

## How to add labeled data

1. Copy `templates/labeled_rounds.csv` (header only) and add one row per sourced round:
   `company_id, round_date, instrument (safe or priced), amount, cap_or_pre_money, source_url,
   notes`, plus optional `stage` and `sector` (allowed values are in `config/model.yaml`).
2. The company must already exist (ingest creates companies from Form D filings).
3. Load it: `uv run markengine labeled load path/to/file.csv`. Invalid rows are rejected with
   line numbers, and the command exits 1 if any were rejected.
4. Rows need an http(s) source_url. Rows whose notes start with SYNTHETIC are refused.
5. Run `uv run markengine backtest --model baseline` and `--model engine`. Aim for 30 or more
   companies with two or more rounds before trusting any verdict.

Record company outcomes with `markengine event add --company-id N --kind shutdown|acquisition
--date YYYY-MM-DD --source-url URL [--price P]`. An acquisition needs a price.

## Getting real labeled data

Form C (Regulation Crowdfunding) has no valuation field, so it cannot fill
`labeled_rounds.csv` by itself. See `docs/FORM_C_FEASIBILITY.md`. It finds rounds and their
terms, and a person prices them from the offering document.

```
uv run markengine labeled extract-formc --since 2026-10-26     # writes data/review/formc_candidates.csv
uv run markengine labeled link-candidates                      # groups candidates by company
uv run markengine labeled validate my_rows.csv                 # checks hand entered rows, loads nothing
uv run markengine labeled load my_rows.csv                     # loads only when validate is clean
uv run markengine report formd-week --since 2026-11-02 --until 2026-11-06
```

* `extract-formc` never writes to `labeled_rounds.csv` or the labeled table. The review file has
  a blank `cap_or_pre_money` column and a `valuation_hint` text snippet where the filing
  mentions one. Fill the cap by hand from the offering document and keep its link as the
  `source_url`. Reviewer columns survive a rerun. Amendments are grouped by offering file
  number and the latest filing wins. Withdrawn offerings (Form C-W) are dropped.
* `link-candidates` resolves each candidate with the same entity resolution as Form D (CIK,
  alias, unique normalized name). It creates a company record by CIK when nothing matches, so
  you get a `company_id` for hand entered rows. Fuzzy matches are never followed.
* `validate` requires company_id, round_date, instrument, amount, cap_or_pre_money and
  source_url, rejects duplicates, future dates and amounts at or below zero, and prints every
  problem for each bad row with its line number.
* `formd-week` reports real Form D counts for a window and says plainly when the inference
  cannot be checked against a known price.

## Archive and scoring

Marks from the mark and positions operations, through the API or the MCP server, are stored in
`marks` with timestamp, valuation date, value, range, grade, inputs, model version and evidence
links. Positions stores one for each company it can value. Simulation and rounds requests do not
store a mark. The table is append only (triggers reject updates and deletes), and a mark
identical to the latest one stored for that company is not stored again. Scoring job:

```
uv run markengine marks score
```

It compares each unscored mark with the company's first labeled round dated after the mark,
records the absolute log error and whether the actual fell in the range, and never rescores a
mark. Marks overridden by a shutdown or acquisition are skipped.

## REST API

```
uv run markengine serve --port 8000
```

| Route | Purpose |
| --- | --- |
| `GET /companies/{id}/mark?as_of=` | value, range, grade, evidence |
| `GET /companies/{id}/rounds?as_of=` | labeled and Form D rounds with flags |
| `POST /positions/mark` | value equity and SAFE positions |
| `GET /indices/{stage}/{sector}?as_of=` | fitted drift index |
| `POST /simulations` | lognormal value distribution at a horizon |

The routes above return an as of time and an evidence list when they succeed. Range and grade
are not always filled, and the evidence list can be empty:

* **Mark and simulation:** a successful response has a range, a grade and evidence.
* **Rounds:** with no usable round and no company event it still succeeds, with `range` and
  `grade` empty. The evidence list is empty if there are no rounds.
* **Positions:** a position that cannot be valued has `error` set and no value, range, grade or
  evidence, inside a successful response. The totals cover only the valued positions. If there
  are none, the total value and range are zero and the total grade is empty.
* **Index:** always has a range and a grade. The evidence list is empty when there are no
  labeled rounds in that stage and sector.

A shutdown or acquisition dated on or before the date overrides the model, and is enough for a
mark, simulation or position even with no usable round. The company value and its range are then
the acquisition price, or zero for a shutdown, and positions are worked out from that value.
Rounds takes its range and grade from that mark too.

| Request | 404 | 422 |
| --- | --- | --- |
| mark, simulations | unknown company | no usable round and no company event, or invalid input |
| rounds | unknown company | invalid input |
| positions | not for an unknown company, which is an `error` on that position | invalid request body |
| indices | not used | unknown stage or sector, or invalid date |

## MCP server

```
uv run markengine mcp
```

Stdio server with `get_company_mark`, `get_company_rounds`, `mark_positions`, `get_index` and
`run_simulation`. It calls the same service code as the REST API. Where the REST API returns 404
or 422, the MCP server returns a tool error. Position errors and empty rounds results are the
same as above.

## Who did what

**Mine:** the idea, the original formulas (the mark and its range, the inferred value from a
Form D, the SAFE position value) and the main rules. Those include: compare against "next round
equals last round", predict only from earlier rounds, keep a part of the model only if it helps
on rounds held back from it, and never invent data.

**AI:** Claude Code wrote the code, the tests, the simulation script and this documentation. The
first version was built by an automated AI process from a written plan.

**Not my original design:** the placeholder numbers, the shrinking of drift estimates, and other
details settled during the build. Also the changes proposed during a later AI review: the three
part time split, the interval needed for "beats baseline", using only filings already public on
the mark date, requiring equity in a filing, never replacing an entered price with a filing, and
the warning on a mark based on a filing that offers equity and debt.
