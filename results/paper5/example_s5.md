# A real DetectiveQA example (question 118-h6)

Selection rule: Fixed rule, in study order: the first annotator-written question where, at 2000 words, the market is right and BM25 and
    LongLLMLingua are wrong, the decider is wrong with the question only, the market keeps at least one clue paragraph and BM25 none.

**Novel:** 118 (59,207 words). **Question:** Who was the murderer of Inoke?

- A: Rolly
- B: Lynn
- C: Francis
- D: Eileen

**Correct answer:** A

**Answers at a 2,000-word budget:** none -> B; market -> A; bm25 -> D; longllmlingua -> D; dense_rerank -> A

**Gold clue paragraphs** (share of each paragraph's sentences kept by the market / BM25):

- paragraph 726 (86 words): market 0%, BM25 0%
- paragraph 1032 (34 words): market 0%, BM25 0%
- paragraph 1231 (38 words): market 0%, BM25 0%
- paragraph 1300 (53 words): market 0%, BM25 0%
- paragraph 1824 (24 words): market 0%, BM25 0%
- paragraph 2228 (55 words): market 0%, BM25 0%
- paragraph 2336 (4 words): market 0%, BM25 0%
- paragraph 2359 (41 words): market 50%, BM25 25%
- paragraph 2366 (193 words): market 0%, BM25 0%
- paragraph 2875 (20 words): market 0%, BM25 0%

**Excerpt of clue paragraph 2359:** ""From the moment I saw your father's photo. Your family resemblance is too obvious. No one could doubt that you are related to him. And this similarity is also evident in the person who came here claiming to be Inoke Yates.""
