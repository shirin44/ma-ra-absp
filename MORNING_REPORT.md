# Morning report (2 December 2026)

## ⚠️ AWS: not confirmed. Please sign in first: `aws sso login --profile AISI`
- **Your AWS sign-in expired at about 22:05 UTC**, during the H3 test (session 2). From then on, my scripts couldn't confirm the shutdown, copy the results or remove the SSH rule.
- **The instance has probably stopped, but this isn't confirmed.** If it worked as set up, the job ended by 23:25 UTC (220-minute limit), and then the service shut the instance down.
  The backup timer was set for 23:44:52 UTC. These settings were checked on the instance at launch. At 00:31 UTC, SSH to its last address timed out, which fits a stopped instance.
- **A temporary SSH rule probably remains:** `sgr-066aaadad1c0a4651` (your IP, 27.65.159.182/32, port 22). The helper script is still running. Once you sign in, it should
  see that the instance is stopped and remove the rule. I'll check both, or you can check the EC2 console.
- **Cost:** session 1 at most $1.13; session 2 not known. It started at 19:41 UTC, so it cost at most about $4.03 if the backup timer had to stop it, or about $3.0–$3.6 if it
  finished as expected. Tonight: **at most about $5.16**, under your $10 cap. All sessions so far: at most about $8.40. These are compute-only estimates.

## H3 test: no results yet
- **I can't confirm whether the test finished.** If it did, the results are saved on the instance's main disk (`/home/ubuntu/ma-ra-absp-103b9d3-1796154294-results`). To get them,
  I'd need to start the instance for about 10 minutes, at a cost of about $0.20. That needs your go-ahead, because your rule says to stop paid work once the sign-in expires. **I haven't seen any H3 results.**
- **No report, figures or paper updates yet,** because they need the results. Session 3 was only for a technical failure, and I haven't used it.

## Done overnight
- **Plan:** `PHASE6_PLAN.md`, pushed before any language model ran on Phase 6 data (`a7c40f0`). The method code was written before your message asked for the plan first; the plan says so.
- **Code:** Decide-Challenge, Chain of Agents (B6), the runner, the report and 67 tests. Small 1.5B debug runs used only dev and calibration data.
- **Session 1:** calibration and the dev check finished without errors. Everything needed to run the test was frozen (`103b9d3`).
- **Exploratory P2 vs ABSP** (H2 test results; post-hoc): `results/phase5/qwen7b_p5/posthoc_p2_vs_absp.md`.

## Before trusting H3: the calibration warning
At the frozen temperatures (15.06; 42.81 for B6), **all 60 calibration cases are escalated, both with full context and with B6**. With full context, argmax accuracy on
long policies is 0.467, below the 0.50 majority rate. B6's notes hit their cap in 262 of 280 cases. **H3 may therefore say little about the challengers.**
Note 1 in the plan records this before the test. It changes nothing in the method or H3, and adds one exploratory argmax analysis.

## Your decisions
1. **Sign in.** I'll then confirm that the instance has stopped, check that the SSH rule is removed, and record the cost.
2. **Get the H3 results:** this needs a short paid start (about 10 minutes, about $0.20), with the same safety steps as before.
3. **Studies X1–X4** (long policies, Mistral-7B, new families, soft-link shortlist): their data is ready, but their plans aren't written or pushed. I'll give you time and cost first.
