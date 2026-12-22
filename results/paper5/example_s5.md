# A real DetectiveQA example (question 142-h3)

Selection rule: Fixed rule, in study order: the first annotator-written question where, at 2000 words, the market is right and BM25 and
    LongLLMLingua are wrong, the decider is wrong with the question only, the market keeps at least one clue paragraph and BM25 none,
    and (added 22 Dec) the recomputed selection is rounding-safe (see rounding_safe).

**Novel:** 142 (66,847 words). **Question:** Who is the person pretending to be Mr. Lemon?

- A: Hiram Fries
- B: Anthony
- C: Boris
- D: Victor Wang

**Correct answer:** D

**Answers at a 2,000-word budget:** none -> A; market -> D; bm25 -> C; longllmlingua -> A; dense_rerank -> C

**Gold clue paragraphs** (share of each paragraph's sentences kept by the market / BM25):

- paragraph 1446 (41 words): market 0%, BM25 0%
- paragraph 2149 (19 words): market 0%, BM25 0%
- paragraph 2922 (13 words): market 0%, BM25 0%
- paragraph 2928 (17 words): market 0%, BM25 50%
- paragraph 3179 (165 words): market 0%, BM25 0%
- paragraph 3186 (11 words): market 33%, BM25 0%
- paragraph 3187 (20 words): market 0%, BM25 0%
- paragraph 3252 (25 words): market 0%, BM25 0%
- paragraph 3272 (98 words): market 11%, BM25 11%
- paragraph 3304 (11 words): market 100%, BM25 0%

**Excerpt of clue paragraph 3304:** ""Allow me to introduce the real Lémon, the French secret agent.""
