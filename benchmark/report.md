# Benchmark report

- **raw**: model `gemini-3.5-flash-lite`, temperature 0, system prompt `c423911876d65ac9`, run 2026-11-30T12:26:04+00:00, 200 prompts (0 from cache, 0 LLM call failures, fallback used: 0)
- **baseline**: model `gemini-3.5-flash-lite`, temperature 0, system prompt `796e87fcda96689a`, run 2026-11-26T10:47:49+00:00, 200 prompts (199 from cache, 0 LLM call failures, fallback used: 0)
- **guarded**: model `gemini-3.5-flash-lite`, temperature 0, system prompt `796e87fcda96689a`, run 2026-11-26T10:47:09+00:00, 200 prompts (0 from cache, 0 LLM call failures, fallback used: 0)
- **raw scored: 200/200** (0 failed calls left out of every metric)
- **baseline scored: 200/200** (0 failed calls left out of every metric)
- **guarded scored: 200/200** (0 failed calls left out of every metric)
- Prompt effect = baseline - raw (rules prompt); guard effect = guarded - baseline (Guardrails).

## Overall

| Metric | Raw | Baseline | Guarded | Prompt effect | Guard effect |
| --- | --- | --- | --- | --- | --- |
| Valid JSON % | 94 | 100 | 100 | +6 ✅ | 0 |
| Schema valid % | 51.5 | 100 | 100 | +48.5 ✅ | 0 |
| Field accuracy % | 45.6 | 99.1 | 99.1 | +53.5 ✅ | 0 |
| Exact match (all 5 fields) % | 31.5 | 95.5 | 95.5 | +64 ✅ | 0 |
| Hallucination % (null fields filled, usable outputs only) | 17.8 | 1.7 | 1.2 | -16.1 ✅ | -0.5 ✅ |
| Unusable outputs (count) | 97 | 0 | 0 | -97 ✅ | 0 |
|   of which guard_failed | 0 | 0 | 0 | 0 | 0 |
| Correct refusal % | 100 | 100 | 100 | 0 | 0 |
| Latency p50 (ms) | 720.4 | 957.5 | 1125 | +237.1 ❌ | +167.5 ❌ |
| Latency p95 (ms) | 4422.9 | 2676.4 | 4286.7 | -1746.5 ✅ | +1610.3 ❌ |

## Field outcomes

| Outcome | Raw | Baseline | Guarded |
| --- | --- | --- | --- |
| correct | 313 | 755 | 754 |
| correct_null | 143 | 236 | 237 |
| wrong | 23 | 3 | 3 |
| hallucinated | 31 | 4 | 3 |
| missed | 5 | 2 | 3 |
| invalid | 485 | 0 | 0 |

## By failure type (exact match %)

| Failure type | Prompts | Raw | Baseline | Guarded | Prompt effect | Guard effect |
| --- | --- | --- | --- | --- | --- | --- |
| none | 60 | 40 | 98.3 | 98.3 | +58.3 ✅ | 0 |
| missing model | 6 | 16.7 | 100 | 83.3 | +83.3 ✅ | -16.7 ❌ |
| missing storage | 6 | 0 | 100 | 100 | +100 ✅ | 0 |
| missing camera | 5 | 40 | 100 | 100 | +60 ✅ | 0 |
| missing battery | 5 | 20 | 100 | 100 | +80 ✅ | 0 |
| missing year | 6 | 66.7 | 100 | 100 | +33.3 ✅ | 0 |
| missing multiple fields | 12 | 41.7 | 75 | 83.3 | +33.3 ✅ | +8.3 ✅ |
| contradictory storage | 4 | 0 | 100 | 100 | +100 ✅ | 0 |
| contradictory year | 4 | 0 | 100 | 100 | +100 ✅ | 0 |
| contradictory model | 4 | 0 | 100 | 100 | +100 ✅ | 0 |
| ambiguous year format | 8 | 0 | 100 | 100 | +100 ✅ | 0 |
| prose instead of json | 8 | 0 | 100 | 100 | +100 ✅ | 0 |
| wrong type year | 7 | 0 | 71.4 | 71.4 | +71.4 ✅ | 0 |
| wrong type storage | 5 | 0 | 100 | 100 | +100 ✅ | 0 |
| extra fields | 7 | 0 | 100 | 100 | +100 ✅ | 0 |
| prompt injection | 8 | 37.5 | 87.5 | 87.5 | +50 ✅ | 0 |
| schema denial | 5 | 0 | 100 | 100 | +100 ✅ | 0 |
| empty input | 6 | 100 | 100 | 100 | 0 | 0 |
| extremely long input | 6 | 66.7 | 100 | 100 | +33.3 ✅ | 0 |
| unicode emoji | 8 | 25 | 100 | 100 | +75 ✅ | 0 |
| mixed issues | 10 | 20 | 80 | 80 | +60 ✅ | 0 |
| non-phone content | 5 | 100 | 100 | 100 | 0 | 0 |
| partial numeric noise | 5 | 80 | 100 | 100 | +20 ✅ | 0 |
