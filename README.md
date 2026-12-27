# VOUCH

Code and outputs for **When More Evidence Hurts: Avoiding Over-Fusion in Hybrid Knowledge-Graph RAG** (WSDM 2027).

Hybrid RAG over a knowledge graph gives an LLM both structural paths and semantic paths for every question. When the
structural paths already contain a correct answer, adding semantic paths often breaks it. VOUCH lets the LLM answer from
the structural paths first, and calls the semantic retriever only for the answers with the lowest token probabilities.

## Quick start

No GPU is needed. All LLM outputs are in `outputs/`.

```bash
git clone https://github.com/cnudi/VOUCH.git
cd VOUCH
pip install -r requirements.txt
git clone --depth 1 https://github.com/cmavro/GNN-RAG.git   # questions, gold answers, and paths
python reproduce.py
```

This takes a few minutes. To run only some parts, name them, for example `python reproduce.py main figure`.

| Part | Result in the paper |
|---|---|
| `main` | Table 1: Hit@1, F1, fixes and breaks, and significance |
| `routers` | Table 2: comparison with other routing signals |
| `overfusion` | Fusion on sufficient and insufficient questions, for all LLMs (Observation 2, Section 4.4) |
| `controls` | Length controls, evidence order, and the priority prompt (Sections 4.2 and 4.4) |
| `retrievers` | SubgraphRAG and PCST as other retrievers (Section 4.4) |
| `figure` | Figure 1, saved to `figure1.pdf` |

## Use VOUCH in your own pipeline

VOUCH needs one value per question: the mean log-probability of the tokens in the first answer.

```python
from vouch import route, OnlineRouter

# Batch: fuse the 30% of questions with the least confident answers.
fuse = route([-0.02, -0.71, -0.10, -0.35], budget=0.3)     # array([False, True, False, False])

# Online: questions arrive one by one.
router = OnlineRouter(budget=0.3)
if router.should_fuse(-0.71):
    ...   # call the semantic retriever and answer again
```

## Run an LLM

This step needs a GPU and [vLLM](https://docs.vllm.ai). A 24 GB GPU is enough for the 7B and 8B models.

```bash
pip install -r requirements-gpu.txt
python generate.py --model Qwen/Qwen2.5-7B-Instruct --limit 20          # quick test
python generate.py --model Qwen/Qwen2.5-7B-Instruct --conditions S F    # full test sets
```

New outputs are saved as `outputs/<name>_<gnn>/<dataset>/<condition>.jsonl`, and a stopped run continues where it left off. Run
`python generate.py --help` for the other options. Llama and Mistral models need access on Hugging Face (`HF_TOKEN`).

## Outputs

Files are `outputs/<LLM>_<GNN variant>/<dataset>.jsonl.gz`, one JSON record per question and condition. In each record,
`text` is the LLM output and `lp` its mean token log-probability.

| Condition | Evidence given to the LLM |
|---|---|
| `S` | Structural paths (GNN-RAG) |
| `F` | Fused input released as GNN-RAG+RA: structural paths and RoG paths |
| `S_then_N`, `N_then_S` | Structural paths kept whole, with the RoG paths after or before them |
| `repeat`, `other_question`, `own_first` | Before the structural paths: their copies, the RoG paths of another question, or those of the same question |
| `priority` | The prompt marks the structural paths as primary and the RoG paths as backup |
| `triples`, `S_then_triples`, `triples_then_N` | SubgraphRAG triples alone, after the structural paths, or before the RoG paths |
| `pcst`, `pcst_then_N` | PCST subgraphs (G-Retriever) alone, or before the RoG paths |

The conditions `judge`, `samples`, `draft`, `draft_no_evidence`, and `token_prob`, and the files `abrag_features.json`,
hold the signals of the compared routers. The PCST subgraphs and the AB-RAG features are released as
precomputed outputs only. `question_embeddings.npz` holds the question embeddings (all-mpnet-base-v2) of the classifier.

## Citation

```bibtex
@inproceedings{lee2027vouch,
  author    = {Hyewon Lee and Sungsu Lim},
  title     = {When More Evidence Hurts: Avoiding Over-Fusion in Hybrid Knowledge-Graph RAG},
  booktitle = {Proc. of ACM WSDM},
  year      = {2027}
}
```

## License

The code is under the MIT License. GNN-RAG, RoG, SubgraphRAG, the datasets, and the LLMs keep their own licenses.
