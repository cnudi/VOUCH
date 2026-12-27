"""Load the inputs released with GNN-RAG and the saved LLM outputs."""
import gzip
import json
import os
import re

DATASETS = ("webqsp", "cwq")
GNN_RAG = os.environ.get("GNN_RAG", "GNN-RAG")
OUTPUTS = os.environ.get("VOUCH_OUTPUTS", "outputs")


def _read_jsonl(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _release_file(run, dataset, gnn):
    return os.path.join(
        GNN_RAG, "llm", "results", run, f"rearev-{gnn}", f"RoG-{dataset}", "RoG", "test",
        f"results_gen_rule_path_RoG-{dataset}_RoG_test_predictions_3_False_jsonl", "False", "predictions.jsonl")


def _paths(prompt):
    found = re.search(r"Reasoning Paths:\n(.*?)\n\nQuestion:", prompt, re.S)
    return [line.strip() for line in found.group(1).split("\n") if line.strip()] if found else []


def _gnn_scores(dataset, gnn, questions):
    """Answer probabilities of the GNN, one list per question."""
    rows = _read_jsonl(os.path.join(GNN_RAG, "llm", "results", "gnn", f"RoG-{dataset}", f"rearev-{gnn}", "test.info"))
    if dataset == "cwq":                      # released in the same order as the LLM runs
        assert len(rows) == len(questions)
        return [[c[1] for c in r["cand"]] for r in rows]
    key = lambda q: re.sub(r"[^a-z0-9]", "", q.lower().replace("##", ""))
    by_question = {key(r["question"]): r for r in rows}
    return [[c[1] for c in by_question.get(key(q), {"cand": []})["cand"]] for q in questions]


def load_questions(dataset, gnn="sbert"):
    """{id: question, gold answers, structural paths, fused paths, GNN scores}, in the released order."""
    path = _release_file("KGQA-GNN-RAG", dataset, gnn)
    if not os.path.exists(path):
        raise SystemExit(
            f"GNN-RAG inputs not found in '{GNN_RAG}'. Run\n"
            "  git clone --depth 1 https://github.com/cmavro/GNN-RAG.git\n"
            "in this folder, or set the environment variable GNN_RAG to an existing clone.")
    structural = _read_jsonl(path)
    fused = {r["id"]: r for r in _read_jsonl(_release_file("KGQA-GNN-RAG-RA", dataset, gnn))}
    scores = _gnn_scores(dataset, gnn, [r["question"] for r in structural])
    return {r["id"]: dict(question=r["question"], gold=r["ground_truth"], S=_paths(r["input"]),
                          F=_paths(fused[r["id"]]["input"]), gnn_scores=g)
            for r, g in zip(structural, scores)}


def output_path(llm, gnn, dataset, condition):
    """File of a new run of generate.py."""
    return os.path.join(OUTPUTS, f"{llm}_{gnn}", dataset, f"{condition}.jsonl")


_released = {}


def _released_outputs(llm, gnn, dataset):
    """{condition: {id: record}} from the released file of one LLM, GNN variant, and dataset."""
    path = os.path.join(OUTPUTS, f"{llm}_{gnn}", f"{dataset}.jsonl.gz")
    if path not in _released:
        runs = {}
        for r in _read_jsonl(path) if os.path.exists(path) else []:
            runs.setdefault(r["condition"], {})[r["id"]] = r
        _released[path] = runs
    return _released[path]


def load_outputs(llm, gnn, dataset, condition):
    """{id: record} of one run, or None if it does not exist. A new run takes the place of the released one."""
    path = output_path(llm, gnn, dataset, condition)
    if os.path.exists(path):
        return {r["id"]: r for r in _read_jsonl(path)}
    return _released_outputs(llm, gnn, dataset).get(condition)
