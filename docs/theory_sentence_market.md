# The sentence market as an optimisation problem: two propositions

These notes are for the paper's formal model (Methodology). Both propositions are checked numerically on 400 random instances in `tests/test_market_theory.py`: P1 against an LP solver, and P2 against brute force.

## Setting
- **Sentences:** i = 1, …, n, with length w_i (words) and density d_i = b_{c(i)} · r_i ≥ 0.
  - b_c is the bid of chunk c's agent.
  - r_i is the sentence's relevance score.
  - The value of buying sentence i is d_i · w_i.
- **Chunks** partition the sentences. Chunk c may sell at most K_c words (K_c = 0.5 × its words).
- **Budget:** at most B words in total.

**The selection problem (P):**
- maximise Σ_i d_i w_i x_i
- subject to:
  - Σ_i w_i x_i ≤ B
  - Σ_{i∈c} w_i x_i ≤ K_c for every chunk c
  - x_i ∈ {0, 1}

**The market (G):** go through the sentences in decreasing d_i, and buy each one that still fits both the budget and its chunk's cap. This is `sentence_market` in `mabsp_study2.py`.

Let:
- LP*(B, K) be the optimum of the relaxation of P, where 0 ≤ x_i ≤ 1
- OPT be the optimum of P
- s = max_i w_i, the longest sentence
- κ = min(B, min_c K_c)

## Proposition 1 (the fractional market is optimal, and has a clearing price)
**Statement:** the fractional market solves the LP relaxation exactly. The fractional market goes through the sentences in decreasing d_i and buys as much of each as the budget and the chunk's cap allow.

**Proof:**
1. Write y_i = w_i x_i, the number of words bought from sentence i.
2. The feasible set is {y : 0 ≤ y_i ≤ w_i, y(c) ≤ K_c, y(S) ≤ B}. This equals the polymatroid of
   f(A) = min(B, Σ_c min(K_c, w(A ∩ c))):
   - Each constraint y(A) ≤ f(A) follows from the original constraints.
   - Conversely, f({i}) ≤ w_i, f(c) ≤ K_c and f(S) ≤ B.
3. f is monotone and submodular. Each min(K_c, w(A ∩ c)) is a concave function of a modular function, a sum of these is submodular, and truncating a monotone submodular function at B keeps it submodular.
4. By Edmonds' greedy theorem, a linear objective with non-negative weights d is maximised over a polymatroid by taking the elements in decreasing weight, each at its largest feasible amount. That is exactly the fractional market. ∎

**Interpretation:**
- In the LP dual there is one price λ per word for the budget, and one scarcity rent μ_c per chunk.
- By complementary slackness, a sentence is bought in full when d_i > λ + μ_{c(i)}, and not at all when d_i < λ + μ_{c(i)}.
- So the market's single clearing price, plus each agent's own cap, implements the optimal allocation without any agent seeing the others' text.

## Proposition 2 (the whole-sentence market is near-optimal when sentences are short)
**Statement:**

  v(G) ≥ LP*(B − s, {K_c − s}) ≥ (1 − s/κ) · OPT   (when s < κ).

**Proof.**
1. Order the sentences by decreasing density, as G does, and let T_k = {1, …, k}.
2. Let f′ be the function f with the capacities reduced to B′ = B − s and K′_c = max(0, K_c − s).
3. Let y′ be the fractional greedy solution for the reduced capacities. By Proposition 1 it is optimal, and its prefix sums are y′(T_k) = f′(T_k).
4. **Claim:** w(G ∩ T_k) ≥ f′(T_k) for every k.
   - **If G rejected some i ≤ k because of the budget:** at that moment it had already bought more than B − w_i ≥ B′ words. So w(G ∩ T_k) ≥ B′ ≥ f′(T_k).
   - **Otherwise,** look at each chunk c:
     - If G rejected some i ∈ c ∩ T_k because of the cap, then w(G ∩ c ∩ T_k) > K_c − w_i ≥ K′_c.
     - If not, G bought all of c ∩ T_k.
     - In both cases, w(G ∩ c ∩ T_k) ≥ min(K′_c, w(T_k ∩ c)).
     - Summing over the chunks gives w(G ∩ T_k) ≥ f′(T_k).
5. **From prefix sums to value:** let a_i = w_i · 1[i ∈ G], let A_k = Σ_{i≤k} a_i and Y′_k = Σ_{i≤k} y′_i, and set d_{n+1} = 0. Since d is non-increasing and non-negative, summation by parts (Abel) gives

   v(G) − Σ_i d_i y′_i = Σ_k (d_k − d_{k+1}) (A_k − Y′_k) ≥ 0.

6. **The second inequality:** scaling any LP-feasible y by θ = 1 − s/κ gives a solution that is feasible for the reduced capacities, because θB ≤ B − s and θK_c ≤ K_c − s. So LP*(B − s, K − s) ≥ θ · LP*(B, K) ≥ θ · OPT. ∎

## What this means for the method
- The fractional market is exactly optimal (P1). The implemented whole-sentence greedy heuristic has the conditional lower bound (1 − s/κ) · OPT when s < κ (P2). Both guarantees concern assigned relevance, not accuracy.
- In study 4, κ is the smaller of the global budget and the smallest actual per-chunk capacity. A chunk with 400 words has a capacity of 200 words, but shorter chunks can have smaller caps. The non-vacuous condition holds in only 12% of InfiniteBench novels and 55% of DetectiveQA novels (post-hoc diagnostics; see `results/market_diagnostics/REPORT.md`).
  - The guarantee is strongest when chunks are large relative to the longest sentence.
  - Raising the cap or the chunk size tightens the bound.
- **Measured gap** (post-hoc, descriptive; `python -m maraabsp.experiments.market_gap` → `results/market_gap/summary.json`): on study 3's 1,667 QuALITY test questions, at all three budgets, the market reaches on average 99.3% of the LP optimum (5th percentile 97.7%, minimum 80.9%). The LP optimum is an upper bound on OPT, so the market is at least this close to the true optimum.
