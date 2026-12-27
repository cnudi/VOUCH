"""Run an LLM on the released GNN-RAG inputs (needs a GPU and vLLM).

Example:
  python generate.py --model Qwen/Qwen2.5-7B-Instruct --conditions S F
  python generate.py --model rmanluo/RoG --name RoG-7B --signals

Outputs go to outputs/<name>_<gnn>/<dataset>/<condition>.jsonl. A stopped run continues where it left off.
"""
import argparse
import json
import os

import numpy as np

from vouch import prompts
from vouch.data import DATASETS, load_questions, output_path
from vouch.scoring import normalize, parse_answers

EVIDENCE_TOKENS = 3000            # evidence limit, set by the context of RoG-7B
CONDITIONS = ("S", "F", "S_then_N", "N_then_S", "priority", "repeat", "other_question", "own_first",
              "S_then_triples", "triples", "triples_then_N")
SUBGRAPHRAG = {"webqsp": "scored_triples/webqsp_240912_unidir_test.pth",
               "cwq": "scored_triples/cwq_240907_unidir_test.pth"}


def semantic_paths(q):
    structural = set(q["S"])
    return [p for p in q["F"] if p not in structural]


def load_triples(dataset, k=100):
    """The k best triples per question, as scored by SubgraphRAG."""
    import torch
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("siqim311/SubgraphRAG", SUBGRAPHRAG[dataset])
    out = {}
    for qid, row in torch.load(path, weights_only=False).items():
        lines = (f"{t[0]} -> {t[1]} -> {t[2]}" for t in row.get("scored_triples", row.get("triples", [])))
        out[str(qid)] = list(dict.fromkeys(lines))[:k]
    return out


class Evidence:
    """Builds the evidence of each condition within the token limit."""

    def __init__(self, dataset, questions, count, conditions):
        self.questions = questions
        self.count = lambda line: count(line) + 1          # one more token for the line break
        self.size = lambda lines: sum(map(self.count, lines))
        self.triples = load_triples(dataset) if any("triples" in c for c in conditions) else {}
        self.next_donor = self._donors() if "other_question" in conditions else {}

    def _donors(self):
        """Pair each question with the one whose semantic paths are closest in length."""
        size = {i: self.size(semantic_paths(q)) for i, q in self.questions.items() if semantic_paths(q)}
        order = sorted(size, key=lambda i: (size[i], i))
        return {i: order[k + 1] if k + 1 < len(order) else order[k - 1] for k, i in enumerate(order)}

    def fit(self, lines, limit=EVIDENCE_TOKENS):
        kept, used = [], 0
        for line in lines:
            used += self.count(line)
            if used > limit:
                break
            kept.append(line)
        return kept

    def lines(self, condition, i):
        q = self.questions[i]
        S, N = q["S"], semantic_paths(q)
        T = self.triples.get(i, [])
        if condition == "S":
            return self.fit(S)
        if condition == "F":                               # released GNN-RAG+RA input
            return self.fit(q["F"])
        if condition in ("S_then_N", "N_then_S"):          # structural paths kept whole
            N = self.fit(N, EVIDENCE_TOKENS - self.size(S))
            return self.fit(S + N if condition == "S_then_N" else N + S)
        if condition == "own_first":
            return self.fit(N + S)
        if condition == "other_question":
            return self.fit((semantic_paths(self.questions[self.next_donor[i]]) if N else []) + S)
        if condition == "repeat":                          # copies of S as long as the semantic paths
            copies, used, target = [], 0, self.size(N)
            while S and used < target:
                copies.append(S[len(copies) % len(S)])
                used += self.count(copies[-1])
            return self.fit(copies + S)
        first = T if condition.startswith("triples") else S
        second = {"S_then_triples": T, "triples": [], "triples_then_N": N}[condition]
        return self.fit(first + [p for p in second if p not in set(first)])

    def prompt(self, condition, i):
        q = self.questions[i]
        if condition == "priority":
            primary = self.fit(q["S"])
            backup = self.fit(semantic_paths(q), EVIDENCE_TOKENS - self.size(primary))
            return prompts.with_priority(q["question"], primary, backup)
        return prompts.with_paths(prompts.ANSWER, q["question"], self.lines(condition, i))


def run(path, ids, make_prompt, llm, params, parse, chunk=512):
    """Generate for the ids that are not in the file yet, and append one JSON line per question."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = {json.loads(line)["id"] for line in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    todo = [i for i in ids if i not in done]
    print(f"{path}: {len(done)} done, {len(todo)} to go", flush=True)
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        results = llm.generate([make_prompt(i) for i in batch], params, use_tqdm=False)
        with open(path, "a", encoding="utf-8") as f:
            for i, r in zip(batch, results):
                f.write(json.dumps({"id": i, **parse(r)}) + "\n")


def token_logprobs(output):
    return [d[t].logprob for t, d in zip(output.token_ids, output.logprobs or []) if d and t in d]


def parse_answer(result):
    lps = token_logprobs(result.outputs[0])
    return dict(text=result.outputs[0].text, lp=float(np.mean(lps)) if lps else 0.0,
                prob=float(np.mean(np.exp(lps))) if lps else 0.0)


def parse_judge(result):
    """log P(yes) - log P(no) of the first token."""
    yes = no = 1e-9
    for token in (result.outputs[0].logprobs or [{}])[0].values():
        word = (token.decoded_token or "").strip().lower()
        yes += float(np.exp(token.logprob)) if word in ("yes", "y") else 0.0
        no += float(np.exp(token.logprob)) if word in ("no", "n") else 0.0
    return dict(score=float(np.log(yes) - np.log(no)))


def parse_draft(result):
    """Mean margin and mean entropy over the first 20 tokens, as in TARG (from the 20 most likely tokens)."""
    margins, entropies = [], []
    for step in result.outputs[0].logprobs or []:
        lp = np.array(sorted((float(t.logprob) for t in step.values()), reverse=True))
        margins.append(float(np.exp(lp[1] - lp[0])) if len(lp) > 1 else 0.0)
        entropies.append(float(-(np.exp(lp) * lp).sum()))
    return dict(margin=float(np.mean(margins or [0.0])), entropy=float(np.mean(entropies or [0.0])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model name")
    ap.add_argument("--name", help="output name (default: last part of the model name)")
    ap.add_argument("--gnn", choices=("sbert", "lmsr"), default="sbert", help="GNN variant of the structural paths")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["S", "F"])
    ap.add_argument("--signals", action="store_true", help="also run the signals of the compared routers (Table 2)")
    ap.add_argument("--limit", type=int, help="only the first questions, for a quick test")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    llama2 = args.model.lower().endswith("rog")
    name = args.name or args.model.split("/")[-1]
    llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=True)
    tokenizer = llm.get_tokenizer()
    count = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    chat = lambda body: prompts.chat_format(body, tokenizer, llama2)
    greedy = lambda n, k: SamplingParams(temperature=0.0, max_tokens=n, logprobs=k, seed=0)

    for ds in args.datasets:
        questions = load_questions(ds, args.gnn)
        ids = list(questions)[:args.limit]
        evidence = Evidence(ds, questions, count, args.conditions)
        out = lambda condition: output_path(name, args.gnn, ds, condition)
        answer_prompt = lambda i: chat(evidence.prompt("S", i))
        for c in args.conditions:
            run(out(c), ids, lambda i: chat(evidence.prompt(c, i)), llm, greedy(128, 1), parse_answer)
        if args.signals:
            text = lambda i: questions[i]["question"]
            run(out("judge"), ids, lambda i: chat(prompts.with_paths(prompts.JUDGE, text(i), evidence.lines("S", i))),
                llm, greedy(1, 20), parse_judge)
            run(out("samples"), ids, answer_prompt, llm,
                SamplingParams(n=5, temperature=0.7, top_p=0.95, max_tokens=64, seed=0),
                lambda r: dict(firsts=[normalize(parse_answers(o.text, not llama2)[0]) for o in r.outputs]))
            run(out("draft"), ids, answer_prompt, llm, greedy(20, 20), parse_draft)
            run(out("draft_no_evidence"), ids, lambda i: chat(prompts.without_evidence(text(i))),
                llm, greedy(20, 20), parse_draft)


if __name__ == "__main__":
    main()
