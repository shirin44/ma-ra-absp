# Morning report (2 December 2026)

## AWS and cost
- **The instance is stopped, and no temporary SSH rule remains.** Both were checked at 00:50 UTC. Your five original rules are unchanged. Nothing is running.
- **Your AWS sign-in expired at about 22:05 UTC**, during the test. The test still finished at 22:11, and the instance shut itself down at 22:21 (its own log).
  At 00:33, after you signed in again, AWS confirmed that it had stopped and the helper removed its SSH rule. I copied the results with your approval (00:40 to 00:50 UTC).
- **Cost (compute-only estimates):** session 1 at most $1.13, the test about $2.69 (stopped at about 22:22), and copying the results about $0.17. **Last night: about $3.99**, under the $10 cap.
  All sessions so far: about $7.23. Session 3 (for a technical rerun) was not needed.

## H3 (Decide-Challenge): not supported, and the test is uninformative about the challengers
- Under the registered cost-sensitive rule, **every method escalated all 219 cases**, including full context. Every loss was 0.863, and every difference and the
  ABSP-to-oracle gap were 0. The fitted temperatures (15.06; 42.81 for Chain of Agents) made all calibration cases escalate.
  I recorded this before the test (Note 1 in the plan) and did not change anything.
- **The challengers flagged spans in only 1 of 219 cases**, because they were asked whether to overturn "escalate". Compression also omitted only
  4 gold-critical spans across the test set, so there was little to recover.
- **Exploratory argmax analysis** (does not change the verdict): DC 2.032 vs P1 2.027 (difference 0.005 [0.000, 0.014]),
  Chain of Agents 2.886, oracle 0.813, always escalate 0.863. Chain of Agents' notes reached their cap in 87.9% of worker calls, so the
  comparison with it may favor DC.
- **Tokens per request in view (a):** DC 6963, Chain of Agents 5552, full context 2483. DC used fewer than Chain of Agents only in view (b) (4721).

## One rule I broke
I generated the H3 report a few minutes **before** committing the raw results: the commit had been blocked because the earlier morning report contained your IP address.
The raw files match the instance's copies (same SHA-256), and the commit message records this. **Your IP is still in one earlier commit** (`9373a36`, in the private repo).
Removing it would mean rewriting the repo history, which I haven't done.

## What's updated
- `results/phase6/qwen7b_p6/REPORT.md` and its figures, generated from the raw results.
- **Section 4:** a new Decide-Challenge subsection. It says that P3 (selective workers inside the controller) was **not built**: your later message replaced it with Decide-Challenge.
- **Section 5:** a new H3 subsection, with a table and figure, using only generated numbers. The paper check passes, and the PDF builds.
- **Not yet updated:** the abstract, introduction, discussion and conclusion still describe two hypotheses. I didn't add H3 to them overnight.

## Your decisions
1. **Next experiment:** should I write a new plan for Decide-Challenge with argmax decisions, or with a temperature fitted on short policies? It would need new test cases, and I'd give you time and cost first.
2. **Paper:** should H3 go into the abstract, introduction and discussion?
3. **Repo history:** should I remove your IP from commit `9373a36` (this needs a force-push), or leave it, since the repo is private?
4. **Studies X1 to X4:** their data is ready, but their plans aren't written.
