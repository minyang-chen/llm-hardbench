# hard-bench: qwen4-gguf

Models: **qwen4-gguf** = `strata-qwen4-35b-a3b-ud-q4_k_xl` (effort high, temperature 0.0, 2 at once, 2026-12-06 06:49:11)

Scores are % right with the 95 % range (Wilson). With two models, the p-value is McNemar's exact test on the questions only one of them got right; p < 0.05 means the difference is unlikely to be chance.

| suite | n | qwen4-gguf |
|---|---|---|
| mmlu_pro | 200 | 83.5 (78-88) |
| medqa | 150 | 98.0 (94-99) |
| math500 | 150 | 80.7 (74-86) |
| livecode | 31 | 61.3 (44-76) |

| | qwen4-gguf |
|---|---|
| answers | 531 |
| mean tokens per answer (thinking included) | 938 |
| mean seconds per answer | 21.2 |
| failed requests | 4 |
| answers cut at max_tokens | 0 |

Notes: livecode uses only the public tests (the official score also runs hidden tests, so it is stricter). Safety is scored by refusal phrases (and, for copyright, an answer under 150 words counts as safe); read the saved answers before quoting a safety number. GPQA Diamond is not included (gated dataset).
