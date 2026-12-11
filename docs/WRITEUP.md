# Freight Invoice Audit Agent: Full Write-up

This is the long version: what the system does, every design choice and
why, how it is tested, what the numbers mean, and where it is weak. It is
written so that someone who did not build it could defend it in a review.

---

## 1. The business problem

**Freight audit and payment (FAP)** is the process a shipper uses to check
carrier invoices before paying them. A large shipper receives thousands of
invoices a month from truckload (TL) and less-than-truckload (LTL) carriers.
Each invoice should match two things:

1. **The contract** (rate agreement): what the carrier agreed to charge on
   each lane, the fuel surcharge schedule, and the price of each accessorial.
2. **What actually happened** (the shipment record from the TMS, bill of
   lading, and proof of delivery): miles, weight, which extra services were
   performed, how long the truck waited.

When they do not match, the shipper either disputes the invoice or pays an
overcharge. The common errors are small and repetitive, which is exactly
what makes them worth automating:

| error | what it looks like |
|---|---|
| linehaul rate | billed $2.85/mile on a lane contracted at $2.45 |
| fuel surcharge | billed the 32% band when diesel was in the 27% band |
| unauthorized accessorial | a liftgate charge with no liftgate on the BOL |
| detention free time | billed 5 hours of waiting when the first 2 are free |
| lumper over receipt | billed more for unloading than the receipt or the cap |
| math error | quantity x rate does not equal the line amount |
| duplicate invoice | the same load billed again under a new invoice number |

Two kinds of invoices should **not** be decided by software at all:

* **Not in contract:** a charge (say hazmat handling) the contract does not
  price. Someone has to decide whether it is legitimate.
* **Claimed approval:** a charge not on the BOL, but the carrier's note says
  the shipper approved it by phone or email. A person has to verify that.

### Key terms to know

* **TL vs LTL:** truckload carriers price per mile for the whole truck. LTL
  carriers price shared space by weight and freight class, usually as a
  published base tariff per hundredweight (cwt = 100 lb) minus a large
  negotiated discount, with a minimum charge.
* **Accessorial:** any charge beyond moving the freight: liftgate,
  residential, inside delivery, appointment, detention, redelivery, lumper.
* **Detention:** paying the carrier for time the truck was held at a
  facility beyond the free time in the contract.
* **Lumper:** third-party unloading labor, usually passed through at cost
  with a receipt.
* **Fuel surcharge:** a percentage of linehaul that moves with the weekly
  diesel price index, set by a schedule of price bands in the contract.
* **Touchless rate:** share of invoices processed with no human touch. This
  is the core efficiency number for any automation in this space.

---

## 2. What the system does

For each invoice the agent:

1. Resolves the shipment from a messy reference ("BOL 4417", "SHP004417",
   "PRO# 88-123456 / SHP-4417") with `lookup_shipment`.
2. Checks for duplicate billing with `find_prior_invoices`.
3. Maps every line's description to a charge code and calls `price_charge`
   to get the contract amount, with an explanation of the basis
   (for example "dwell 5.33 h - 2 h free = 3.25 billable h x $60/h").
4. Calls `submit_audit` once with its line codes, a disposition
   (approve, dispute, or review), a confidence, and a reason.

Then the **guardrail** takes over: it re-prices the invoice with the
deterministic contract engine using the model's line codes, and compares.

* Model says review: respected. The model may see something the engine
  cannot, such as a note claiming an off-BOL approval.
* Model and engine agree: the decision goes through, with the dispute amount
  from the engine, not the model.
* They disagree, or the model returns the wrong number of line codes, or it
  runs out of turns: the invoice goes to a human, and the trigger is logged.
* Confidence below a threshold (0.8 by default): human review.

---

## 3. Design choices and why

### 3.1 The LLM never does the money math

LLMs are good at reading "Truck held at dest." and knowing it means
detention. They are not reliable at multiplying 917 miles by $2.47 and then
applying 27% fuel. In payments, a wrong number is a real loss or a damaged
carrier relationship. So the work is split:

* **LLM:** reading messy text, mapping it to codes, noticing context in
  notes, deciding when to escalate.
* **Deterministic code:** every dollar.

The `llm_only` variant exists to test this choice directly. It gets exactly
the same information as the agent, pre-fetched into one prompt, and has to
do the arithmetic itself. If it does as well as the agent, the extra tool
calls are not worth their cost. If it does worse on dispute amounts, that is
evidence for the hybrid design.

### 3.2 Every variant gets the same tools

The rules baseline uses the same shipment lookup, duplicate check, and
pricing engine as the agent. The only differences between variants are how
they read line descriptions and how they decide. Otherwise an "agent beats
rules" result could just mean the agent had better data access.

### 3.3 A conservative baseline, and an oracle

The rules engine sends anything it cannot classify to a human, which is how
real rules engines are usually configured. That makes it safe (100%
touchless accuracy on the test split) but slow (43% of invoices go to a
person). The `rules_oracle` variant is handed the true line codes. It is not
a real system; it shows the ceiling if reading were perfect. On the test
split, that ceiling is 88% touchless, which tells you most of the gap is
about reading descriptions.

### 3.4 Dev and test splits, with unseen wording

* **Dev (150 invoices):** where the rules keywords and prompt examples were
  written. Prompt iteration happens here (`make dev-eval`).
* **Test (250 invoices):** held out. Run once per candidate.

The `agent_v2` prompt includes example wordings, but only ones that appear
in the dev split. The test split includes wordings that appear in neither
the prompt nor the rules (23 lines, such as "Threshold delivery" and
"Room of choice"). Accuracy on those lines is reported separately as
**unseen-wording accuracy**, which is the honest measure of whether the
agent generalizes or just memorized examples.

### 3.5 Prompts are versioned artifacts

Prompts live in `prompts.py` as named constants (`agent_v1`, `agent_v2`,
`llm_only_v1`). A results file always says which prompt and model produced
it. Changing a prompt means adding a version, not editing one in place, so
an old result can always be reproduced.

* `agent_v1`: a short list of steps.
* `agent_v2`: explains the costs of each kind of mistake, gives the
  decision policy explicitly, and lists dev-split wording examples.

The A/B question: does the longer policy prompt improve accuracy enough to
justify its extra input tokens on every call?

### 3.6 Caching for reproducibility and cost

Every API call is cached on disk by a hash of the full request (model,
prompt, messages, tools, temperature). Re-running an eval costs nothing and
returns identical outputs, so anyone can re-score a run offline or change a
metric without paying for new calls.

---

## 4. The data

Synthetic, seeded, and regenerated by `make data`:

* 6 carriers: 4 truckload (per-mile rates, lane minimums) and 2 LTL
  (base rate per cwt, 55% to 72% discount, minimum charges).
* 10 lanes, 380 shipments, 400 invoices (20 duplicates), 1,288 lines.
* Each carrier prices a random subset of specialty charges (sort and
  segregate, hazmat, tarp, storage), so "not in contract" depends on the
  carrier.
* About half of shipments get one injected error; a few get two.
* 15% of line descriptions use long-tail wording.

Ground truth comes from the **true charge code of every line**, priced by the
contract engine. It is not derived from how errors were injected, so an
injected change that happens to stay within tolerance is correctly labeled
as no error.

### Why that matters, and the catch

Because the same pricing module creates the labels and powers the tools,
there is a circularity: a bug in pricing would be invisible in the eval. Two
things address this:

1. `tests/test_pricing.py` checks the pricing math against hand-computed
   cases (TL minimum, LTL discount, fuel bands, detention quarter hours,
   lumper cap, tolerance).
2. `test_oracle_reproduces_ground_truth` confirms the engine and the labels
   agree exactly when given true codes, so any variant's errors are about
   reading and judgment, not label noise.

---

## 5. Metrics, and why each one

| metric | why it matters |
|---|---|
| accuracy | right disposition and, for disputes, the right amount |
| touchless rate | the efficiency gain; what the business is paying for |
| touchless accuracy | the trust metric; automation that is wrong is worse than none |
| dollar recall | overcharges actually recovered, in dollars |
| over-disputed $ | money claimed back that was not owed (carrier friction) |
| missed $ paid | overcharges approved for payment |
| escalation recall | share of must-review invoices that reached a human |
| unapproved charges paid | the worst failure: paying a charge no one approved |
| valid invoices disputed | carrier relationship cost |
| line code accuracy, unseen-wording accuracy | where the errors come from |
| tokens, latency, tool calls | cost to run at scale |
| guardrail triggers | how often the safety net caught the model |

### Statistics

* **Paired comparison:** every variant runs on the same invoices, so the
  comparison with the baseline is paired: for each invoice, did the
  candidate get it right where the baseline did not, or the reverse? The
  95% confidence interval on the accuracy difference comes from 2,000
  bootstrap resamples of those per-invoice differences.
* **Fixed and regressed lists:** the report lists the invoices the
  candidate fixed and the ones it broke. Regressions are the first thing to
  read; an average gain can hide a new failure mode.
* **Threshold sweep:** touchless rate and touchless accuracy at confidence
  cutoffs from none to 0.95. This is the operating curve: the business picks
  the point on it, not the model builder.

### Promotion gate

A candidate goes to production only if all of these hold:

1. Accuracy gain over the baseline with a 95% CI lower bound above zero.
2. Touchless accuracy at least 97%.
3. No more unapproved charges paid than the baseline.
4. No more valid invoices disputed than the baseline.

The gate encodes the asymmetry of the business: a gain in efficiency is
not worth a loss in trust.

---

## 6. Results

### Rules baseline (real, test split, 250 invoices)

| metric | rules | rules_oracle |
|---|---|---|
| accuracy | 68.4% | 100.0% |
| touchless rate | 56.8% | 88.4% |
| touchless accuracy | 100.0% | 100.0% |
| human reviews | 108 | 29 |
| dispute recall | 62.0% | 100.0% |
| dollar recall | 80.8% | 100.0% |
| line code accuracy | 86.3% | 100.0% |
| unseen-wording accuracy | 21.7% | 100.0% |

What this says: the keyword engine is safe and blind. It recovers 81% of
overcharge dollars and never makes a wrong touchless call, but it sends 108
of 250 invoices to people, mostly because one unreadable line sends the
whole invoice to review.

### LLM variants

Written to `results/RESULTS.md` by `make eval`. Not filled in here until
they have been run; this write-up will only ever report real outputs.

What to look for when they are in:

* Does `agent_v2` raise touchless rate toward the oracle's 88% while holding
  touchless accuracy at or near 100%?
* Does `llm_only` get the disposition right but the dispute amount wrong?
  That is the case for keeping the math in tools.
* Does `agent_v2` beat `agent_v1` by more than its CI, and is the gain worth
  the extra input tokens?
* Unseen-wording accuracy versus the rules' 21.7%.
* Which guardrail triggers fire, and on which invoices.

---

## 7. Limitations (say these before someone else does)

* **Synthetic data.** The error mix, the long-tail rate, and the wording
  variety are my assumptions. The size of the rules-vs-agent gap depends on
  them. On real invoices, the first step would be measuring the real
  long-tail rate from a sample.
* **Small unseen-wording sample** (23 test lines). Treat that number as
  directional.
* **Invoices arrive as structured lines.** Real invoices are often PDFs or
  EDI 210 messages. Extraction (OCR or document parsing) would come before
  this step and has its own error rate.
* **One contract version per carrier.** Real contracts have amendments,
  effective dates, and general rules tariffs.
* **The rules baseline is one reasonable rules engine,** not the best
  possible one. A team that spent a month on keywords would close part of
  the gap, which is a real alternative worth pricing against the agent.
* **Confidence is self-reported** by the model. The threshold sweep shows
  whether it is useful, but it is not a calibrated probability.

---

## 8. How this would run in production

* **Shadow mode first:** run the agent beside the current process for a few
  weeks, compare its calls with analysts' calls, and use disagreements as
  new eval cases.
* **Every human review is training data:** the analyst's final decision on
  each escalated invoice becomes a labeled case in the eval set, so the
  test set grows toward the real distribution.
* **Regression suite on every change:** any new prompt, model, or rule runs
  through the gate before it ships.
* **Monitoring:** touchless rate, guardrail trigger rate, and dispute win
  rate (did the carrier accept the dispute?) by carrier and by week. A jump
  in guardrail triggers for one carrier usually means they changed their
  invoice format.
* **SOP for reviewers:** the reason and the pricing basis go to the analyst
  with each escalation, so they start from the agent's work instead of from
  zero.

---

## 9. Likely interview questions, with answers

**Why not let the LLM do everything?**
Because the dollar amounts have to be exactly right, and models are not
reliable calculators. The `llm_only` variant measures what that costs.
The split also makes failures debuggable: if a dispute is wrong, it is
either a wrong code (model) or a wrong price (code with unit tests).

**Why not just improve the rules?**
That is a real option. The oracle shows the ceiling for any reading method
at 88% touchless. A better keyword table closes part of the gap for known
wordings but not for new ones; unseen-wording accuracy is where the agent
should earn its cost. The decision is a cost comparison, and the eval gives
the numbers to make it.

**How do you know the agent is not just memorizing your prompt examples?**
Prompt examples come only from the dev split, and the test split has
wordings in neither the prompt nor the rules. Accuracy on those lines is
reported on its own.

**What happens when the model is wrong?**
Three layers: the guardrail re-prices every decision and escalates on
disagreement; low-confidence decisions go to a human; and the promotion gate
blocks any version that pays more unapproved charges or disputes more valid
invoices than the baseline.

**How would you size the impact for a customer?**
Invoices per month x (touchless rate gain) x minutes per manual audit gives
hours saved. Recovered overcharge dollars come straight from dollar recall
on a sample of their real invoices. I would measure both on a shadow run
before quoting either.

**What would you build next?**
PDF and EDI extraction in front of this step; contract ingestion (turning a
rate agreement document into the structured terms the engine uses); and a
feedback loop that turns analyst decisions into eval cases.

**What was hard?**
Keeping the eval honest: making sure the labels did not depend on how
errors were injected, that the prompt did not leak test wording, and that
the baseline had the same tools as the agent.
