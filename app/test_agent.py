"""Run 9 test questions through the Zenmart LangGraph agent."""

from __future__ import annotations

import sys
import time

from agent import run_agent

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

QUESTIONS = [
    ("Q1", "How many days do I have to return an item."),
    ("Q2", "What is the standard shipping fee."),
    ("Q3", "What happens after too many failed login attempts."),
    ("Q4", "How long is the warranty on Zenmart brand products."),
    ("Q5", "Can I pay with a gift card."),
    ("Q6", "How do I earn loyalty points."),
    ("Q7", "Do you charge customs duties on international orders."),
    ("Q8", "I want my money back, what do I do."),
    ("Q9", "What is the capital of France."),
    ("Q10", "What is the fee for a diagnostic check on a repair."),
    ("Q11", "Can I cancel my order after it has shipped."),
    ("Q12", "Do you ship to Canada."),
]


def main() -> None:
    selected = None
    if len(sys.argv) > 1:
        selected = {int(n) for n in sys.argv[1].split(",") if n.strip().isdigit()}
    total_calls = 0
    wall_started = time.perf_counter()
    for label, question in QUESTIONS:
        if selected is not None and int(label[1:]) not in selected:
            continue
        result = run_agent(question)
        total_calls += result.llm_call_count
        print(f"{label}: {question}")
        print(f"  ANSWER: {result.final_answer}")
        print(f"  SOURCES: {result.sources}")
        print(f"  TRACE: {' -> '.join(result.trace)}")
        print(f"  QUERIES: {result.queries_used}")
        for attempt, verdicts in enumerate(result.grade_verdicts, 1):
            for verdict in verdicts:
                print(
                    f"  GRADE attempt {attempt}: {verdict['source']} "
                    f"chunk {verdict['chunk_index']} relevant={verdict['relevant']}"
                )
        print(f"  LLM_CALLS: {result.llm_call_count}  ELAPSED: {result.elapsed_seconds:.2f}s")
        print(f"  REGEN: {result.regeneration_count}  VERIFY: {result.verify_verdict}  UNSUPPORTED: {result.unsupported_claims}")
        print()
    print(
        f"TOTAL_LLM_CALLS: {total_calls}  "
        f"TOTAL_WALL_TIME: {time.perf_counter() - wall_started:.1f}s"
    )


if __name__ == "__main__":
    main()
