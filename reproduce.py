"""Rebuild the tables and Figure 1 from the saved outputs (CPU only, a few minutes).

  python reproduce.py                    everything
  python reproduce.py main figure        only some parts: main, routers, overfusion, controls, retrievers, figure
"""
import argparse
import json
import os
from statistics import median

import numpy as np

from vouch import route
from vouch.data import DATASETS, OUTPUTS, load_outputs, load_questions
from vouch.scoring import hit_at_1, holm, normalize, paired_bootstrap, parse_answers, set_f1

BUDGET = 0.3
LLMS = ("RoG-7B", "Qwen2.5-7B", "Llama-3.1-8B", "Qwen2.5-32B")
MORE_LLMS = ("Mistral-7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Phi-4", "Qwen3-8B-thinking")
SETTINGS = [(llm, gnn, ds) for llm in LLMS for gnn in ("sbert", "lmsr") for ds in DATASETS]
_questions = {}


def questions(ds, gnn):
    if (ds, gnn) not in _questions:
        _questions[ds, gnn] = load_questions(ds, gnn)
    return _questions[ds, gnn]


class Setting:
    """Per-question results of one LLM, GNN variant, and dataset."""

    def __init__(self, llm, gnn, ds, first="S", fused="F"):
        self.llm, self.gnn, self.ds, self.chat = llm, gnn, ds, not llm.startswith("RoG")
        self.q = questions(ds, gnn)
        self.first, self.second = self.load(first), self.load(fused)
        if self.first is None or self.second is None:
            raise FileNotFoundError(f"no saved outputs for {llm} {gnn} {ds} ({first}, {fused})")
        self.ids = [i for i in self.q if i in self.first and i in self.second]
        self.s, self.f = self.hits(self.first), self.hits(self.second)
        self.c = np.array([self.first[i]["lp"] for i in self.ids])
        self.sufficient = np.array([self._sufficient(self.q[i]) for i in self.ids])

    @staticmethod
    def _sufficient(q):
        """An entity of the structural paths is a gold answer."""
        entities = {normalize(e) for p in q["S"] for e in p.split(" -> ")[0::2]}
        return any(normalize(g) in entities for g in q["gold"])

    def load(self, condition):
        return load_outputs(self.llm, self.gnn, self.ds, condition)

    def hits(self, outputs):
        return np.array([hit_at_1(outputs[i]["text"], self.q[i]["gold"], self.chat) for i in self.ids], float)

    def f1(self, outputs):
        return np.array([set_f1(outputs[i]["text"], self.q[i]["gold"], self.chat) for i in self.ids])

    def routed(self, signal=None):
        """Hit@1 per question when the 30% of questions with the lowest signal are fused."""
        return np.where(route(self.c if signal is None else signal, BUDGET), self.f, self.s)

    def __str__(self):
        return f"{self.llm:18s} {self.gnn:5s} {self.ds:6s}"


def main_table():
    print("\nTable 1. Hit@1, set F1, and fixes / breaks at b = 0.3")
    rows = []
    for setting in SETTINGS:
        x = Setting(*setting)
        fuse, v = route(x.c, BUDGET), x.routed()
        rows.append((x, v, fuse, paired_bootstrap(v - x.f)))
    adjusted = holm([r[3][3] for r in rows])
    ratios = []
    for (x, v, fuse, (d, lo, hi, _)), p in zip(rows, adjusted):
        fix, brk = (x.f > x.s), (x.f < x.s)
        f1_s, f1_f = x.f1(x.first), x.f1(x.second)
        ratios.append(((fix & fuse).sum() / (brk & fuse).sum(), fix.sum() / brk.sum()))
        print(f"{x} | S {100 * x.s.mean():.1f}  fuse {100 * x.f.mean():.1f}  VOUCH {100 * v.mean():.1f} | "
              f"F1 {100 * f1_f.mean():.1f}/{100 * np.where(fuse, f1_f, f1_s).mean():.1f} | "
              f"{fix.sum()}/{brk.sum()} -> {(fix & fuse).sum()}/{(brk & fuse).sum()} | "
              f"VOUCH - fuse {d:+.1f} [{lo:+.1f}, {hi:+.1f}]{' significant' if p < 0.05 else ''}")
    gains = [r[3][0] for r in rows]
    print(f"above always fusing in {sum(g > 0 for g in gains)} of {len(gains)}, lowest {min(gains):+.1f} | "
          f"fixes per break (median): VOUCH {median(r[0] for r in ratios):.1f}, always fuse {median(r[1] for r in ratios):.1f}")


def gnn_entropy(scores):
    p = np.asarray(scores, float)
    if not len(p) or p.sum() <= 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def classifier(x, embeddings, repeats=20):
    """Question classifier: trained on one half of the questions to predict a fix, applied to the other half."""
    from sklearn.linear_model import LogisticRegression
    X = np.stack([embeddings[i] for i in x.ids]).astype(np.float32)
    y, scores = ((x.s == 0) & (x.f == 1)).astype(int), []
    for seed in range(repeats):
        order = np.random.default_rng(seed).permutation(len(y))
        a, b, p = order[:len(y) // 2], order[len(y) // 2:], np.zeros(len(y))
        for train, test in ((a, b), (b, a)):
            model = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[train], y[train])
            p[test] = model.predict_proba(X[test])[:, 1]
        scores.append(x.routed(-p).mean())
    return np.mean(scores)


def router_table():
    print("\nTable 2. Hit@1 when fusing the 30% of questions that each signal ranks lowest (SBERT)")
    stored = np.load(os.path.join(OUTPUTS, "question_embeddings.npz"))
    columns = {}
    for llm in ("RoG-7B", "Qwen2.5-7B"):
        with open(os.path.join(OUTPUTS, f"{llm}_sbert", "abrag_features.json")) as f:
            abrag = json.load(f)
        for ds in DATASETS:
            x = Setting(llm, "sbert", ds)
            column = lambda name, key: np.array([r[key] for r in map(x.load(name).get, x.ids)], float)
            samples = x.load("samples")
            first = {i: normalize(parse_answers(x.first[i]["text"], x.chat)[0]) for i in x.ids}
            agreement = np.array([np.mean([a == first[i] for a in samples[i]["firsts"]]) for i in x.ids])
            features = np.array([abrag[ds][i] for i in x.ids])       # answer-evidence similarity, rerank variance
            conf = np.clip(0.7 * column("token_prob", "prob") + 0.05 * features[:, 0] + 0.25 * features[:, 1], 0, 1)
            columns[llm, ds] = {
                "Random (expected)": x.s.mean() + BUDGET * (x.f.mean() - x.s.mean()),
                "GNN entropy": x.routed(-np.array([gnn_entropy(x.q[i]["gnn_scores"]) for i in x.ids])).mean(),
                "VOUCH: mean log-probability": x.routed().mean(),
                "VOUCH: mean entropy": x.routed(-column("draft", "entropy")).mean(),
                "Classifier": classifier(x, dict(zip(stored[ds + "_ids"].tolist(), stored[ds]))),
                "TARG: margin, no evidence": x.routed(-column("draft_no_evidence", "margin")).mean(),
                "LLM judge": x.routed(column("judge", "score")).mean(),
                "Sample agreement": x.routed(agreement + 1e-3 * x.c).mean(),
                "AB-RAG": x.routed(conf).mean()}
    print(f"{'':30s}" + "".join(f"{llm + ' ' + ds:>20s}" for llm, ds in columns))
    for name in next(iter(columns.values())):
        print(f"{name:30s}" + "".join(f"{100 * c[name]:20.1f}" for c in columns.values()))


def overfusion():
    print("\nOver-fusion. Change in Hit@1 from fusing, on sufficient and on insufficient questions")
    rows = [Setting(*setting) for setting in SETTINGS]
    adjusted = holm([paired_bootstrap((x.f - x.s)[x.sufficient])[3] for x in rows])
    for llm in MORE_LLMS:
        for ds in DATASETS:
            rows.append(Setting(llm, "sbert", ds))
    for k, x in enumerate(rows):
        d = x.f - x.s
        mean, lo, hi, _ = paired_bootstrap(d[x.sufficient])
        note = " significant" if k < len(adjusted) and adjusted[k] < 0.05 else ""
        print(f"{x} | sufficient {mean:+.1f} [{lo:+.1f}, {hi:+.1f}]{note} | insufficient {100 * d[~x.sufficient].mean():+.1f} | "
              f"VOUCH - fuse {100 * (x.routed() - x.f).mean():+.1f}")


def controls():
    print("\nControls. Change in Hit@1 against structure only (SBERT), on sufficient questions")
    for llm in LLMS:
        for ds in DATASETS:
            x, cells = Setting(llm, "sbert", ds), []
            has_semantic = np.array([bool(set(x.q[i]["F"]) - set(x.q[i]["S"])) for i in x.ids])
            for name in ("repeat", "other_question", "own_first", "S_then_N", "N_then_S"):
                # The added text replaces the semantic paths, so its three rows use the questions that have such paths.
                keep = x.sufficient if "then" in name else x.sufficient & has_semantic
                d = (x.hits(x.load(name)) - x.s)[keep]
                cells.append("{} {:+.1f} [{:+.1f}, {:+.1f}]".format(name, *paired_bootstrap(d)[:3]))
            if x.load("priority"):                            # run with RoG-7B and Qwen2.5-7B
                gap = 100 * (x.hits(x.load("priority")) - x.f).mean()
                cells.append(f"priority prompt - fuse {gap:+.1f} (all questions)")
            print(f"{x} | " + " | ".join(cells))


def retrievers():
    print("\nOther retrievers (SBERT, b = 0.3). VOUCH minus always fusing")
    pairs = (("GNN paths, then SubgraphRAG triples", "S", "S_then_triples"),
             ("SubgraphRAG triples, then RoG paths", "triples", "triples_then_N"),
             ("PCST subgraphs, then RoG paths", "pcst", "pcst_then_N"))
    for title, first, fused in pairs:
        cells = []
        for llm in LLMS:
            for ds in DATASETS:
                x = Setting(llm, "sbert", ds, first, fused)
                cells.append(f"{llm} {ds} {100 * (x.routed() - x.f).mean():+.1f}")
        print(f"{title}: " + " | ".join(cells))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shares = np.arange(0, 101, 10)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for ax, ds in zip(axes, DATASETS):
        x = Setting("RoG-7B", "sbert", ds)
        curve = [100 * np.where(route(x.c, b / 100), x.f, x.s).mean() for b in shares]
        ax.plot([0, 100], [curve[0], curve[-1]], ":", color="#8C8C8C", label="Random routing")
        ax.axhline(curve[-1], ls="--", color="#8E79B8", label="Always fuse")
        ax.plot(shares, curve, "o-", ms=3, color="#3B6FB6", label="VOUCH")
        ax.plot(30, curve[3], "o", mfc="none", mec="#3B6FB6", ms=9)
        ax.set(xlabel="Questions fused (%)", ylabel="Hit@1", title={"webqsp": "WebQSP", "cwq": "CWQ"}[ds])
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figure1.pdf")
    print("\nFigure 1 saved to figure1.pdf")


PARTS = dict(main=main_table, routers=router_table, overfusion=overfusion, controls=controls,
             retrievers=retrievers, figure=figure)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", metavar="part", help=", ".join(PARTS))
    chosen = ap.parse_args().parts or list(PARTS)
    unknown = [p for p in chosen if p not in PARTS]
    if unknown:
        ap.error(f"unknown part: {', '.join(unknown)} (choose from {', '.join(PARTS)})")
    for part in chosen:
        PARTS[part]()
