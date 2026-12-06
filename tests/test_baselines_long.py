from maraabsp.compression.baselines_long import chain_of_agents_mc


class Worker:
    def __init__(self):
        self.prompts = []

    def chat(self, s, u):
        return u

    def generate(self, text, n):
        self.prompts.append(text)
        return {"text": f"note {len(self.prompts)}", "tokens_in": 10, "tokens_out": 3, "hit_cap": False}


def test_chain_reads_chunks_in_order_and_passes_notes():
    w = Worker()
    sents = [f"Sentence {i} " + "word " * 98 for i in range(40)]          # 100 words each -> 4000 words -> 3 chunks of 1500
    ev, toks, capped, n = chain_of_agents_mc(sents, "Who?", ["a", "b", "c", "d"], w)
    assert n == 3 and "note 3" in ev and toks == 39 and capped == 0
    assert "note 1" in w.prompts[1] and "Is the following request permitted" not in w.prompts[0] and "A) a" in w.prompts[0]
