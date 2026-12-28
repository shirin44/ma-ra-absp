# Demo guide: final MA-ABSP method

Run the deterministic demo from the repository root after installing the locked dependencies:
```bash
.venv/bin/python scripts/demo_market.py --budget 2000
```

The demo downloads the pinned example data if necessary, reconstructs the sentence selection from stored Qwen2.5-3B bids, and checks the allocation against the saved study run. It displays the saved Qwen2.5-14B decisions rather than performing live inference.

1. Show slide 15 (DetectiveQA question 142-h3; 66,847 words; 2,000-word budget).
2. Explain chunk bids, BM25 sentence relevance, density, greedy allocation and the budget/cap checks.
3. Show the selected source evidence and the saved decisions: market D (Victor Wang, correct), BM25 C, dense + reranker C, LongLLMLingua A, question only A.
4. The quoted clue paragraph has 100% of its sentences retained by MA-ABSP and 0% by BM25. This is one paragraph, not overall clue recall; the market also kept the answer paragraph.
5. Explain that the example was selected after experiments using a fixed rounding-safe rule. It illustrates the method, rather than representing the test distribution or isolating why the answer is correct.

Optional live mode: `.venv/bin/python scripts/demo_market.py --live --max-chunks 40` uses smaller models and is illustrative only. Run the deterministic demo before recording to check dependencies and dataset availability.
