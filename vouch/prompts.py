"""Prompts. The answer prompt is the one released with GNN-RAG."""

ANSWER = ("Based on the reasoning paths, please answer the given question. Please keep the answer as simple "
          "as possible and return all the possible answers as a list.")
PRIORITY = ("Based on the reasoning paths, please answer the given question. Answer from the primary reasoning paths; "
            "use the backup reasoning paths only if the primary paths do not contain the answer. "
            "Please keep the answer as simple as possible and return all the possible answers as a list.")
NO_EVIDENCE = ("Please answer the given question. Please keep the answer as simple as possible and return all the "
               "possible answers as a list.")
JUDGE = ("Based on the reasoning paths, decide whether they contain enough information to answer the question. "
         "Reply with Yes or No only.")


def _question(q):
    return "Question:\n" + q.rstrip("?").strip() + "?"


def with_paths(instruction, question, paths):
    return f"{instruction}\n\nReasoning Paths:\n" + "\n".join(paths) + f"\n\n{_question(question)}"


def with_priority(question, primary, backup):
    return (f"{PRIORITY}\n\nPrimary Reasoning Paths:\n" + "\n".join(primary) + "\n\nBackup Reasoning Paths:\n"
            + ("\n".join(backup) if backup else "(none)") + f"\n\n{_question(question)}")


def without_evidence(question):
    return f"{NO_EVIDENCE}\n\n{_question(question)}"


def chat_format(body, tokenizer, llama2=False):
    """RoG-7B uses the Llama-2 format of the GNN-RAG release; other LLMs use their own chat template."""
    if llama2:
        return f"[INST] <<SYS>>\n<</SYS>>\n{body} [/INST]"
    return tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
