"""Retrieval metrics (no API key needed) and, with --llm, answer metrics.

python evaluate.py                 # hybrid retrieval
python evaluate.py --mode bm25     # compare: keywords only
python evaluate.py --mode vector   # compare: embeddings only
python evaluate.py --llm           # also check answers, citations, abstention
"""
import argparse
import json
import time

from dotenv import load_dotenv

from rag.ingest import load_chunks
from rag.retriever import Retriever


def relevant(chunk, case) -> bool:
    text = chunk.text.lower()
    return chunk.source == case["source"] and all(s.lower() in text for s in case["must"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    load_dotenv()

    cases = json.load(open("eval/questions.json", encoding="utf-8"))
    answerable = [c for c in cases if c["source"]]
    retriever = Retriever(load_chunks(), args.mode)

    hits = mrr = precision = 0
    for case in answerable:
        chunks, similarity = retriever.search(case["question"], args.k)
        flags = [relevant(c, case) for c in chunks]
        hits += any(flags)
        mrr += 1 / (flags.index(True) + 1) if any(flags) else 0
        precision += sum(flags) / args.k
        if not any(flags):
            print("MISS:", case["question"])
    n = len(answerable)
    print(f"\nmode={args.mode} questions={n} k={args.k}")
    print(f"Hit@{args.k}: {hits / n:.2f}  MRR: {mrr / n:.2f}  Precision@{args.k}: {precision / n:.2f}")

    if not args.llm:
        return
    from rag.pipeline import ask

    correct = cited = abstained = 0
    for case in cases:
        result = ask(retriever, case["question"])
        reply = result["answer"].lower().replace(" ", "")
        if case["source"]:
            ok = all(s.lower().replace(" ", "") in reply for s in case["must"])
            correct += ok
            cited += any(c.source == case["source"] for _, c in result["sources"])
        else:
            ok = not result["sources"]
            abstained += ok
        print("PASS" if ok else "CHECK", f"sim={result['similarity']}", case["question"])
        print("     ", result["answer"][:200])
        time.sleep(13)  # stay under free-tier rate limits
    print(f"\nKeyword correctness: {correct / n:.2f}  Source accuracy: {cited / n:.2f}  "
          f"Abstention: {abstained}/{len(cases) - n}")


if __name__ == "__main__":
    main()
