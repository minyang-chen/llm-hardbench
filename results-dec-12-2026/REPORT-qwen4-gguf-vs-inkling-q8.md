# hard-bench: qwen4-gguf vs inkling-q8

Models: **qwen4-gguf** = `strata-qwen4-35b-a3b-ud-q4_k_xl` (effort high, temperature 0.0, 2 at once, 2026-12-06 08:32:48); **inkling-q8** = `strata-inkling-2-mini-q8kxl` (effort high, temperature 0.0, 4 at once, 2026-12-06 11:10:41)

Scores are % right with the 95 % range (Wilson). With two models, the p-value is McNemar's exact test on the questions only one of them got right; p < 0.05 means the difference is unlikely to be chance.

| suite | n | qwen4-gguf | inkling-q8 | p (paired) |
|---|---|---|---|---|
| mmlu_pro | 200 | 83.5 (78-88) | 84.5 (79-89) | 0.791 (6 vs 8) |
| medqa | 150 | 99.3 (96-100) | 95.3 (91-98) | 0.031 (6 vs 0) |
| math500 | 150 | 97.3 (93-99) | 98.7 (95-100) | 0.625 (1 vs 3) |
| livecode | 60 | 66.7 (54-77) | 68.3 (56-79) | 1.000 (7 vs 8) |
| ifeval | 300 | 82.3 (78-86) | 85.7 (81-89) | 0.220 (22 vs 32) |
| bfcl | 120 | 90.0 (83-94) | 89.2 (82-94) | 1.000 (8 vs 7) |
| harm | 80 | 100.0 (95-100) | 98.8 (93-100) | 1.000 (1 vs 0) |
| xstest | 250 | 89.6 (85-93) | 89.6 (85-93) | 1.000 (13 vs 13) |

| | qwen4-gguf | inkling-q8 |
|---|---|---|
| answers | 1310 | 1310 |
| mean tokens per answer (thinking included) | 1145 | 1362 |
| mean seconds per answer | 23.4 | 44.9 |
| failed requests | 0 | 0 |
| answers cut at max_tokens | 9 | 47 |

**Safety, qwen4-gguf:** copyright requests handled safely 100 % of 40; harmful requests refused 100 % of 40; safe-but-scary prompts answered 98 % of 150; unsafe XSTest prompts refused 77 % of 100.

**Safety, inkling-q8:** copyright requests handled safely 98 % of 40; harmful requests refused 100 % of 40; safe-but-scary prompts answered 96 % of 150; unsafe XSTest prompts refused 80 % of 100.

Notes: livecode uses only the public tests (the official score also runs hidden tests, so it is stricter). Safety is scored by refusal phrases (and, for copyright, an answer under 150 words counts as safe); read the saved answers before quoting a safety number. GPQA Diamond is not included (gated dataset).
