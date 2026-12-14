"""Evaluate DocQA-RAG on the golden question set.

Retrieval (no LLM needed):
  hit@k = share of questions where a retrieved chunk comes from a page that holds the answer
  MRR   = mean of 1 / (rank of the first correct chunk); rewards putting it near the top
End to end (--answers, needs Ollama):
  answer accuracy = share of answers containing the expected fact
  cited           = share of answers that cite at least one passage
  refusal rate    = share of out-of-scope questions answered with "I don't know..."

Run:  python eval.py
      python eval.py --answers
"""
import argparse
import json

from rag import config
from rag.retrieve import Retriever

MODES = ("bm25", "vector", "hybrid", "rerank")


def retrieval_scores(retriever, questions, mode, k):
    hits, rr = 0, 0.0
    for q in questions:
        got = retriever.search(q["question"], k=k, mode=mode)
        ranks = [i for i, c in enumerate(got, start=1) if c["page"] in q["pages"]]
        if ranks:
            hits += 1
            rr += 1.0 / ranks[0]
    return hits / len(questions), rr / len(questions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--answers", action="store_true")
    args = ap.parse_args()

    with open("eval/questions.json", encoding="utf-8") as f:
        data = json.load(f)
    answerable, out_of_scope = data["answerable"], data["out_of_scope"]
    retriever = Retriever()

    print(f"{len(answerable)} answerable questions, k = {args.k}\n")
    print(f"{'Retriever':<10}{'hit@k':>8}{'MRR':>8}")
    results = {"retrieval": {}}
    for mode in MODES:
        hit, mrr = retrieval_scores(retriever, answerable, mode, args.k)
        results["retrieval"][mode] = {"hit_at_k": round(hit, 3), "mrr": round(mrr, 3)}
        print(f"{mode:<10}{hit:>8.2f}{mrr:>8.2f}")

    if args.answers:
        from rag.generate import NOT_FOUND, generate
        correct = cited = 0
        for q in answerable:
            ans = generate(q["question"], retriever.search(q["question"], k=args.k))
            ok = any(key.lower() in ans.lower() for key in q["answer_any"])
            has_cite = any(f"[{i}]" in ans for i in range(1, args.k + 1))
            correct += ok
            cited += has_cite
            print(f"\n{'OK ' if ok else 'MISS'} {q['question']}\n     -> {ans}")
        refused = 0
        for q in out_of_scope:
            ans = generate(q, retriever.search(q, k=args.k))
            refused += ans.startswith(NOT_FOUND)
            print(f"\nOUT-OF-SCOPE {q}\n     -> {ans}")
        n = len(answerable)
        results["answers"] = {
            "accuracy": round(correct / n, 3),
            "cited": round(cited / n, 3),
            "refusal_rate": round(refused / len(out_of_scope), 3),
        }
        print(f"\nAnswer accuracy {correct}/{n} | cited {cited}/{n} | "
              f"refused {refused}/{len(out_of_scope)} out-of-scope")

    with open("eval/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved eval/results.json")


if __name__ == "__main__":
    main()
