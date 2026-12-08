"""Study 5 (plans/MA_ABSP_STUDY5.md): LongLLMLingua with the official package (llmlingua 0.2.2), run in .venv_lll (transformers 4.x).

  .venv_lll/bin/python scripts/longllmlingua_compress.py NOVELS QUESTIONS OUT MODEL

NOVELS: {cluster, chunks}; QUESTIONS: {id, cluster, question, budgets}. For every question and budget B (words), the novel's
400-word chunks are compressed question-aware to about B words. The target in tokens is B times the novel's tokens per word
(measured with the compressor's tokenizer); the caller cuts any output over B words. Settings: the LongLLMLingua example in the
package README, except reorder_context="original" (every method in the study shows evidence in source order).
Appends one row per (question, budget) to OUT; a restart skips finished pairs. Standalone: imports nothing from the repo."""
import json
import os
import sys
import time

from llmlingua import PromptCompressor

SETTINGS = dict(condition_in_question="after_condition", reorder_context="original", dynamic_context_compression_ratio=0.3,
                condition_compare=True, context_budget="+100", rank_method="longllmlingua")


def main(novels, questions, out, model):
    nov = {}
    for s in open(novels):
        r = json.loads(s)
        nov[r["cluster"]] = r["chunks"]
    done = set()
    try:
        for s in open(out):
            r = json.loads(s)
            done.add((r["id"], r["B"]))
    except FileNotFoundError:
        pass
    c = PromptCompressor(model_name=model, device_map=os.environ.get("LLL_DEVICE", "cuda"))
    tpw = {}
    for s in open(questions):
        q = json.loads(s)
        ch = nov[q["cluster"]]
        if q["cluster"] not in tpw:
            text = " ".join(ch)
            tpw[q["cluster"]] = len(c.tokenizer(text, add_special_tokens=False).input_ids) / max(1, len(text.split()))
        for B in q["budgets"]:
            if (q["id"], B) in done:
                continue
            t0 = time.time()
            r = c.compress_prompt(ch, question=q["question"], target_token=int(B * tpw[q["cluster"]]), **SETTINGS)
            with open(out, "a") as f:
                f.write(json.dumps({"id": q["id"], "B": B, "text": r["compressed_prompt"], "origin_tokens": r["origin_tokens"],
                                    "compressed_tokens": r["compressed_tokens"], "tokens_per_word": tpw[q["cluster"]],
                                    "seconds": round(time.time() - t0, 2), "settings": SETTINGS}) + "\n")
        print(f"{time.strftime('%H:%M:%S')} lll {q['id']}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
