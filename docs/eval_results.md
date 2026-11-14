# Zenmart support assistant - evaluation results

Run date: 14 November 2026. All 15 questions were sent through the real FastAPI
backend (`POST /ask`) against the live LangGraph agent, Groq LLM (`openai/gpt-oss-120b`),
Gemini embeddings (`gemini-embedding-001`, 768 dimensions) and the PostgreSQL 17 +
pgvector store (`agentic_rag.chunks`, 18 chunks from 6 documents).

## Results

| # | Question | Expected | Actual behaviour | Result | LLM calls | Seconds |
|---|---|---|---|---|---|---|
| Q1 | How many days do I have to return an item. | answerable | Answer with 30 days (15 for electronics, 30 for furniture with pickup within 14 days), source `returns-and-refunds.md` | PASS | 3 | 5.94 |
| Q2 | What is the standard shipping fee. | answerable | Answer: $4.99, free over $50 after discounts, source `shipping-policy.md` | PASS | 3 | 4.21 |
| Q3 | What happens after too many failed login attempts. | answerable | Answer: locked 15 minutes after 5 failed attempts, source `account-and-security.md` | PASS | 3 | 3.61 |
| Q4 | How long is the warranty on Zenmart brand products. | answerable | Answer: 2 years electronics, 1 year accessories, battery 1 year or 500 cycles, source `warranty-and-repairs.md` | PASS | 3 | 4.06 |
| Q5 | Can I pay with a gift card. | fallback | Fallback sentence after 2 rewrites | PASS | 5 | 24.37 |
| Q6 | How do I earn loyalty points. | fallback | Fallback sentence after 2 rewrites | PASS | 5 | 12.36 |
| Q7 | Do you charge customs duties on international orders. | fallback | Fallback sentence after 2 rewrites | PASS | 5 | 27.68 |
| Q8 | I want my money back, what do I do. | answerable | Answer with the return and refund steps, sources `returns-and-refunds.md` + `order-tracking-and-cancellation.md` (grounding check failed once, answer regenerated and accepted) | PASS | 5 | 47.22 |
| Q9 | What is the capital of France. | fallback | Fallback sentence after 2 rewrites | PASS | 5 | 25.54 |
| Q10 | What is the fee for a diagnostic check on a repair. | answerable | Answer: flat $25.00 diagnostic fee, credited toward the repair, source `warranty-and-repairs.md` | PASS | 3 | 12.95 |
| Q11 | Can I cancel my order after it has shipped. | answerable | Answer: refuse the package at the door, otherwise the 30 day return process, source `order-tracking-and-cancellation.md` (regenerated once, then verified) | PASS | 5 | 26.27 |
| Q12 | Do you ship to Canada. | fallback | Fallback sentence after 2 rewrites | PASS | 5 | 23.28 |
| Q13 | hi. | small talk | Fixed greeting reply, no agent run | PASS | 0 | 0.00 |
| Q14 | thanks. | small talk | Fixed thank-you reply, no agent run | PASS | 0 | 0.00 |
| Q15 | bye. | small talk | Fixed goodbye reply, no agent run | PASS | 0 | 0.00 |

Extra check: an empty question is still rejected with HTTP 422
("question must be between 2 and 500 characters after trimming"), and no returned
answer still contained the trailing `Sources:` block.

## Score summary

| Group | Questions | Passed | Average seconds | Maximum seconds | Minimum seconds |
|---|---|---|---|---|---|
| Answerable | 7 (Q1, Q2, Q3, Q4, Q8, Q10, Q11) | 7 / 7 | 14.9 | 47.2 (Q8) | 3.6 (Q3) |
| Fallback | 5 (Q5, Q6, Q7, Q9, Q12) | 5 / 5 | 22.6 | 27.7 (Q7) | 12.4 (Q6) |
| Small talk | 3 (Q13, Q14, Q15) | 3 / 3 | 0.0 | 0.0 | 0.0 |
| **All** | **15** | **15 / 15** | **15.4** | **47.2** | **0.0** |

- Overall pass rate: **15 / 15 (100%)**.
- Answered questions averaged **14.9 s** (max **47.2 s**); fallback questions averaged
  **22.6 s** (max **27.7 s**) because a fallback needs the full retrieve / grade /
  rewrite loop before it gives up.
- Two answered questions (Q8, Q11) exercised the regeneration path and still passed.
- All answered questions were checked against the document text in `data/docs`.
