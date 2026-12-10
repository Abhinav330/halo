# Experiment log

Written by `Benchmarking/experiments.py` from the saved replies. Do not edit it by hand.

- Examiner version: `10cd5f40daa2`. Normal prompt version: `d989276c6807`. Rulebook 2.0.0, Dataset B v1.0.0.
- One reply per case, no seed and no top_p sent (so the host's default), except in the settings experiment: 3 replies per case, and top_p where it is listed.
- Right statuses, macro-F1, rules, false assurance and TP / FP / FN / TN cover valid reports only. Positive means the reader must act: `gap` or `insufficient_information`.
- Thinking is the host's count, or an estimate from the text length where the host gives none. The short analysis is always an estimate.
- Cost is generation only, at Nebius list prices of 3 Dec 2026. Judge calls and stalled calls are not in it.
- Test runs are for reporting. Choices are made on train and eval cases.

## Benchmarks: the 102 test cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-t0.3-low-s1 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v5c-checkpoint-300-t0.3-low-s1/` |
| sft-v5c-checkpoint-300-t0.3-low-s0 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v5c-checkpoint-300-t0.3-low-s0/` |
| sft-v6-checkpoint-260 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6/merged/checkpoint-260 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v6-checkpoint-260/` |
| sft-v5c-checkpoint-300 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v5c-checkpoint-300/` |
| sft-v7-checkpoint-280 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v7/merged/checkpoint-280 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v7-checkpoint-280/` |
| sft-v5c-checkpoint-300-t0.3-low-s2 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v5c-checkpoint-300-t0.3-low-s2/` |
| sft-v6b-checkpoint-260 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6b/merged/checkpoint-260 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v6b-checkpoint-260/` |
| sft-v2-checkpoint-75-t0.3-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v2-checkpoint-75-t0.3-low/` |
| sft-v4-checkpoint-180 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4/merged/checkpoint-180 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/sft-v4-checkpoint-180/` |
| qwen4-max | qwen/qwen4-max | openrouter.ai | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/qwen4-max/` |
| dsC-c63-test | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | test | 102 | `Benchmarking/dsC-c63-test/` |
| deepseek-V41-Flash-1017 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/deepseek-V41-Flash-1017/` |
| kimi-k3.1-pro | moonshotai/Kimi-K3.1-Pro | Nebius | normal | low | 1.0 | 16000 | test | **10 of 102, unfinished** | `Benchmarking/kimi-k3.1-pro/` |
| deepseek-V41-Flash-1017-detailed | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | detailed `1c96fb590db5` | low | 1.0 | 16000 | test | 102 | `Benchmarking/deepseek-V41-Flash-1017-detailed/` |
| qwen4-35b-a3b | qwen/qwen4-35b-a3b | openrouter.ai | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/qwen4-35b-a3b/` |
| inkling-2-small | thinkingmachines/Inkling-2-Small | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/inkling-2-small/` |
| qwen3.8-27b | Qwen/Qwen3.8-27B | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/qwen3.8-27b/` |
| sft-v2-checkpoint-75-recount | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/sft-v2-checkpoint-75-recount/` |
| glm-5.2 | zai-org/GLM-5.2 | Nebius | normal | low | 1.0 | 16000 | test | **10 of 102, unfinished** | `Benchmarking/glm-5.2/` |
| glm-5.3-flash | zai-org/GLM-5.3-Flash | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/glm-5.3-flash/` |
| base-test-t0.3-low-s1 | roger33303/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/base-test-t0.3-low-s1/` |
| gpt-oss-20b-t0.3-low | openai/gpt-oss-20b | openrouter.ai | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/gpt-oss-20b-t0.3-low/` |
| base-test-t0.3-low-s2 | roger33303/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/base-test-t0.3-low-s2/` |
| mistral-large-4-0 | mistralai/mistral-large-4-0 | openrouter.ai | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/mistral-large-4-0/` |
| base-test-t0.3-low-s0 | roger33303/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | test | 102 | `Benchmarking/base-test-t0.3-low-s0/` |
| gpt-oss-20b-recount | openai/gpt-oss-20b | openrouter.ai | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/gpt-oss-20b-recount/` |
| gpt-oss-120b | openai/gpt-oss-120b | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/gpt-oss-120b/` |
| sft-v2-checkpoint-75 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/sft-v2-checkpoint-75/` |
| gpt-oss-20b | openai/gpt-oss-20b | openrouter.ai | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/gpt-oss-20b/` |
| nemotron-3.5-lightning | nvidia/Nemotron-3_5-Lightning | Nebius | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/nemotron-3.5-lightning/` |
| qwen3-30b-a3b-2507 | Qwen/Qwen3-30B-A3B-Instruct-2507 | Nebius | normal | low | 1.0 | 16000 | test | **10 of 102, unfinished** | `Benchmarking/qwen3-30b-a3b-2507/` |
| sft-checkpoint-75 | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora/merged/checkpoint-75 | localhost:8000 | normal | low | 1.0 | 16000 | test | 102 | `Benchmarking/sft-checkpoint-75/` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-t0.3-low-s1 | 0.894 (0.87 to 0.91) | 100% | 90.6% | 0.886 | 98% | 11.8% | 682 / 70 / 91 / 1448 |
| sft-v5c-checkpoint-300-t0.3-low-s0 | 0.891 (0.87 to 0.91) | 100% | 90.2% | 0.883 | 98% | 11.5% | 684 / 79 / 89 / 1439 |
| sft-v6-checkpoint-260 | 0.891 (0.87 to 0.91) | 100% | 87.8% | 0.860 | 98% | 8.8% | 705 / 140 / 68 / 1378 |
| sft-v5c-checkpoint-300 | 0.891 (0.87 to 0.91) | 100% | 90.0% | 0.882 | 98% | 11.5% | 684 / 80 / 89 / 1438 |
| sft-v7-checkpoint-280 | 0.881 (0.86 to 0.90) | 99% | 87.8% | 0.857 | 98% | 8.6% | 698 / 145 / 66 / 1353 |
| sft-v5c-checkpoint-300-t0.3-low-s2 | 0.876 (0.84 to 0.90) | 99% | 89.7% | 0.876 | 99% | 12.8% | 667 / 76 / 98 / 1428 |
| sft-v6b-checkpoint-260 | 0.875 (0.85 to 0.90) | 100% | 87.3% | 0.852 | 98% | 11.8% | 682 / 128 / 91 / 1390 |
| sft-v2-checkpoint-75-t0.3-low | 0.857 (0.82 to 0.89) | 98% | 88.8% | 0.867 | 97% | 13.4% | 653 / 86 / 101 / 1394 |
| sft-v4-checkpoint-180 | 0.855 (0.83 to 0.88) | 99% | 83.9% | 0.817 | 98% | 9.6% | 689 / 205 / 73 / 1300 |
| qwen4-max | 0.839 (0.80 to 0.88) | 95% | 89.9% | 0.877 | 99% | 13.9% | 624 / 77 / 101 / 1372 |
| dsC-c63-test | 0.818 (0.76 to 0.87) | 92% | 90.0% | 0.879 | 99% | 12.3% | 623 / 72 / 87 / 1319 |
| deepseek-V41-Flash-1017 | 0.789 (0.75 to 0.83) | 95% | 83.3% | 0.785 | 98% | 17.0% | 599 / 113 / 123 / 1335 |
| kimi-k3.1-pro | 0.776 (0.58 to 0.92) | 90% | 89.0% | 0.861 | 100% | 17.6% | 61 / 3 / 13 / 132 |
| deepseek-V41-Flash-1017-detailed | 0.768 (0.71 to 0.82) | 90% | 86.4% | 0.830 | 98% | 14.9% | 569 / 97 / 100 / 1274 |
| qwen4-35b-a3b | 0.742 (0.68 to 0.80) | 88% | 85.2% | 0.806 | 95% | 15.6% | 559 / 80 / 103 / 1292 |
| inkling-2-small | 0.720 (0.67 to 0.78) | 87% | 86.9% | 0.843 | 83% | 15.4% | 567 / 97 / 103 / 1243 |
| qwen3.8-27b | 0.707 (0.65 to 0.76) | 90% | 84.6% | 0.810 | 80% | 21.5% | 555 / 77 / 152 / 1288 |
| sft-v2-checkpoint-75-recount | 0.649 (0.58 to 0.71) | 78% | 85.1% | 0.814 | 93% | 17.9% | 472 / 90 / 104 / 1114 |
| glm-5.2 | 0.587 (0.34 to 0.81) | 70% | 89.3% | 0.861 | 83% | 13.7% | 44 / 2 / 7 / 97 |
| glm-5.3-flash | 0.453 (0.38 to 0.53) | 57% | 84.9% | 0.817 | 82% | 19.4% | 369 / 48 / 89 / 788 |
| base-test-t0.3-low-s1 | 0.429 (0.38 to 0.48) | 79% | 62.7% | 0.558 | 57% | 38.0% | 384 / 239 / 239 / 958 |
| gpt-oss-20b-t0.3-low | 0.422 (0.36 to 0.48) | 73% | 65.7% | 0.570 | 58% | 33.2% | 362 / 183 / 180 / 895 |
| base-test-t0.3-low-s2 | 0.415 (0.36 to 0.47) | 75% | 62.6% | 0.546 | 55% | 33.6% | 386 / 239 / 198 / 889 |
| mistral-large-4-0 | 0.401 (0.32 to 0.49) | 48% | 86.8% | 0.836 | 92% | 19.7% | 281 / 29 / 69 / 666 |
| base-test-t0.3-low-s0 | 0.389 (0.33 to 0.45) | 70% | 63.5% | 0.550 | 55% | 34.5% | 325 / 199 / 182 / 859 |
| gpt-oss-20b-recount | 0.286 (0.23 to 0.34) | 54% | 62.7% | 0.560 | 50% | 36.5% | 267 / 138 / 155 / 613 |
| gpt-oss-120b | 0.273 (0.21 to 0.34) | 44% | 70.4% | 0.649 | 54% | 32.3% | 214 / 112 / 102 / 549 |
| sft-v2-checkpoint-75 | 0.077 (0.03 to 0.13) | 9% | 86.7% | 0.836 | 90% | 7.5% | 48 / 9 / 5 / 111 |
| gpt-oss-20b | 0.068 (0.04 to 0.11) | 15% | 59.7% | 0.494 | 56% | 54.6% | 49 / 18 / 59 / 169 |
| nemotron-3.5-lightning | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |
| qwen3-30b-a3b-2507 | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |
| sft-checkpoint-75 | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-t0.3-low-s1 | 950 | 1,293 | none | 3,081 | 0 | not known |
| sft-v5c-checkpoint-300-t0.3-low-s0 | 963 | 1,433 | none | 3,119 | 0 | not known |
| sft-v6-checkpoint-260 | 1,028 | 1,593 | none | 3,116 | 0 | not known |
| sft-v5c-checkpoint-300 | 963 | 1,374 | none | 3,102 | 0 | not known |
| sft-v7-checkpoint-280 | 1,000 | 1,442 | none | 3,203 | 0 | not known |
| sft-v5c-checkpoint-300-t0.3-low-s2 | 950 | 1,283 | none | 3,072 | 0 | not known |
| sft-v6b-checkpoint-260 | 940 | 1,323 | none | 3,167 | 0 | not known |
| sft-v2-checkpoint-75-t0.3-low | 1,001 | 1,364 | none | 3,101 | 0 | not known |
| sft-v4-checkpoint-180 | 988 | 1,349 | none | 3,159 | 0 | not known |
| qwen4-max | 3,836 | 10,039 | none | 6,485 | 0 | $3.475 |
| dsC-c63-test | 8,450 | 18,504 | 1,008 | 11,624 | 0 | $1.572 |
| deepseek-V41-Flash-1017 | 6,697 | 13,399 | none | 9,153 | 2 | $1.253 |
| kimi-k3.1-pro | 1,488 | 3,482 | none | 3,994 | 0 | not known |
| deepseek-V41-Flash-1017-detailed | 6,264 | 16,000 | 1,040 | 9,443 | 5 | $1.294 |
| qwen4-35b-a3b | 6,684 | 16,000 | none | 9,399 | 7 | $0.363 |
| inkling-2-small | 1,816 | 3,263 | none | 4,849 | 0 | $0.637 |
| qwen3.8-27b | 5,856 | 10,725 | none | 9,092 | 0 | $2.987 |
| sft-v2-checkpoint-75-recount | 1,069 | 3,193 | none | 3,212 | 0 | not known |
| glm-5.2 | 9,091 | 14,592 | none | 11,930 | 3 | not known |
| glm-5.3-flash | 1,317 | 4,498 | none | 3,852 | 0 | $0.262 |
| base-test-t0.3-low-s1 | 731 | 5,710 | none | 2,457 | 0 | not known |
| gpt-oss-20b-t0.3-low | 748 | 3,846 | none | 2,470 | 0 | not known |
| base-test-t0.3-low-s2 | 747 | 5,277 | none | 2,548 | 0 | not known |
| mistral-large-4-0 | 13,080 | 15,999 | none | 14,907 | 49 | $3.502 |
| base-test-t0.3-low-s0 | 622 | 2,609 | none | 2,202 | 0 | not known |
| gpt-oss-20b-recount | 585 | 2,425 | none | 2,042 | 0 | not known |
| gpt-oss-120b | 935 | 2,164 | none | 3,258 | 0 | $0.266 |
| sft-v2-checkpoint-75 | 1,069 | 3,193 | none | 3,212 | 0 | not known |
| gpt-oss-20b | 585 | 2,425 | none | 2,042 | 0 | not known |
| nemotron-3.5-lightning | 15,952 | 16,000 | none | 15,984 | 101 | not known |
| qwen3-30b-a3b-2507 | 0 | 0 | none | 3,250 | 0 | not known |
| sft-checkpoint-75 | 0 | 0 | none | 2,385 | 0 | not known |

### LLM judge (DeepSeek-V4.1-Flash-1017)

| Run | Pass rate | Right for the right reason | Control fail rate | Reports judged | Failed calls |
| --- | --- | --- | --- | --- | --- |
| deepseek-V41-Flash-1017 | 93.2% | 74.0% | 90.6% | 97 | 0 |
| deepseek-V41-Flash-1017-detailed | 93.6% | 72.7% | 88.3% | 92 | 0 |
| inkling-2-small | 94.1% | 71.1% | 90.1% | 88 | 1 |
| qwen3.8-27b | 91.8% | 69.7% | 88.2% | 90 | 2 |
| glm-5.3-flash | 92.2% | 44.1% | 90.7% | 57 | 1 |
| gpt-oss-120b | 82.4% | 25.5% | 91.6% | 45 | 0 |
| gpt-oss-20b | 59.7% | 5.2% | 91.5% | 15 | 0 |
| nemotron-3.5-lightning | none | 0.0% | none | 0 | 0 |

## Benchmarks: eval cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v6-checkpoint-260-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6/merged/checkpoint-260 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v6-checkpoint-260-eval/` |
| sft-v4-checkpoint-180-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4/merged/checkpoint-180 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v4-checkpoint-180-eval/` |
| sft-v6-checkpoint-320-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6/merged/checkpoint-320 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v6-checkpoint-320-eval/` |
| sft-v2-checkpoint-75-eval-t0-medium | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | medium | 0.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0-medium/` |
| sft-v5c-checkpoint-300-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v5c-checkpoint-300-eval/` |
| sft-v7-checkpoint-280-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v7/merged/checkpoint-280 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v7-checkpoint-280-eval/` |
| sft-v2-checkpoint-75-eval-t0.3-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.3-low/` |
| sft-v2-checkpoint-75-eval-r2-t0.2-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.2 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-r2-t0.2-low/` |
| sft-v2-checkpoint-75-eval-t0-high | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | high | 0.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0-high/` |
| sft-v6b-checkpoint-260-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6b/merged/checkpoint-260 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v6b-checkpoint-260-eval/` |
| sft-v5c-checkpoint-180-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-180 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v5c-checkpoint-180-eval/` |
| sft-v5c-checkpoint-240-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-240 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v5c-checkpoint-240-eval/` |
| sft-v3-checkpoint-150-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v3/merged/checkpoint-150 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v3-checkpoint-150-eval/` |
| sft-v2-checkpoint-75-eval-t0.3-high | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | high | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.3-high/` |
| sft-v6-checkpoint-300-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v6/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v6-checkpoint-300-eval/` |
| sft-v2-checkpoint-75-eval-r2-t0.1-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.1 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-r2-t0.1-low/` |
| sft-v2-checkpoint-75-eval-t0-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0-low/` |
| sft-v2-checkpoint-75-eval-t0.6-high | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | high | 0.6 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.6-high/` |
| sft-v2-checkpoint-75-eval-t0.3-medium | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | medium | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.3-medium/` |
| sft-v2-checkpoint-75-eval-t0.6-medium | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | medium | 0.6 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.6-medium/` |
| sft-v2-checkpoint-75-eval-r2-t0-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-r2-t0-low/` |
| sft-v2-checkpoint-75-eval-t0.6-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 0.6 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t0.6-low/` |
| sft-v5b-checkpoint-380-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5b/merged/checkpoint-380 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v5b-checkpoint-380-eval/` |
| dsC-c63-eval | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | eval | 102 | `Benchmarking/dsC-c63-eval/` |
| sft-v4-checkpoint-180-s0.75-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4/merged/checkpoint-180-s0.75 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v4-checkpoint-180-s0.75-eval/` |
| sft-v2-checkpoint-75-s0.75-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75-s0.75 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-s0.75-eval/` |
| sft-v5a-checkpoint-620-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5a/merged/checkpoint-620 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v5a-checkpoint-620-eval/` |
| deepseek-V41-Flash-1017-eval | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | eval | 102 | `Benchmarking/deepseek-V41-Flash-1017-eval/` |
| sft-v2-checkpoint-75-eval-t1-low | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | low | 1.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t1-low/` |
| sft-v2-checkpoint-75-eval-t1-high | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | high | 1.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t1-high/` |
| sft-v2-checkpoint-75-eval-t1-medium | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75 | localhost:8000 | normal | medium | 1.0 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-eval-t1-medium/` |
| sft-v2-checkpoint-75-s0.5-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75-s0.5 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-s0.5-eval/` |
| base-eval | charlie-halo/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/base-eval/` |
| sft-v4-checkpoint-180-s0.5-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v4/merged/checkpoint-180-s0.5 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v4-checkpoint-180-s0.5-eval/` |
| sft-v2-checkpoint-75-s0.25-eval | roger33303/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v2/merged/checkpoint-75-s0.25 | localhost:8000 | normal | low | 0.3 | 16000 | eval | 102 | `Benchmarking/sft-v2-checkpoint-75-s0.25-eval/` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v6-checkpoint-260-eval | 0.885 (0.87 to 0.90) | 100% | 88.3% | 0.863 | 98% | 10.1% | 724 / 107 / 81 / 1423 |
| sft-v4-checkpoint-180-eval | 0.880 (0.86 to 0.90) | 99% | 86.5% | 0.846 | 98% | 8.1% | 734 / 167 / 65 / 1343 |
| sft-v6-checkpoint-320-eval | 0.878 (0.86 to 0.90) | 100% | 88.5% | 0.866 | 98% | 11.8% | 710 / 99 / 95 / 1431 |
| sft-v2-checkpoint-75-eval-t0-medium | 0.875 (0.86 to 0.89) | 100% | 88.5% | 0.864 | 97% | 13.8% | 694 / 94 / 111 / 1436 |
| sft-v5c-checkpoint-300-eval | 0.875 (0.85 to 0.90) | 99% | 89.2% | 0.870 | 98% | 13.0% | 695 / 74 / 104 / 1445 |
| sft-v7-checkpoint-280-eval | 0.872 (0.85 to 0.89) | 99% | 87.2% | 0.854 | 98% | 10.1% | 716 / 146 / 80 / 1371 |
| sft-v2-checkpoint-75-eval-t0.3-low | 0.871 (0.85 to 0.89) | 100% | 88.7% | 0.865 | 97% | 14.5% | 688 / 85 / 117 / 1445 |
| sft-v2-checkpoint-75-eval-r2-t0.2-low | 0.870 (0.85 to 0.89) | 100% | 88.1% | 0.860 | 97% | 14.3% | 690 / 92 / 115 / 1438 |
| sft-v2-checkpoint-75-eval-t0-high | 0.868 (0.84 to 0.89) | 99% | 88.9% | 0.869 | 97% | 13.9% | 684 / 88 / 110 / 1429 |
| sft-v6b-checkpoint-260-eval | 0.865 (0.84 to 0.89) | 99% | 88.2% | 0.858 | 97% | 12.8% | 691 / 87 / 101 / 1427 |
| sft-v5c-checkpoint-180-eval | 0.865 (0.85 to 0.88) | 100% | 85.7% | 0.837 | 98% | 11.8% | 710 / 148 / 95 / 1382 |
| sft-v5c-checkpoint-240-eval | 0.863 (0.83 to 0.89) | 98% | 88.0% | 0.861 | 98% | 10.7% | 707 / 109 / 85 / 1392 |
| sft-v3-checkpoint-150-eval | 0.860 (0.83 to 0.89) | 98% | 87.2% | 0.850 | 98% | 10.8% | 696 / 122 / 84 / 1392 |
| sft-v2-checkpoint-75-eval-t0.3-high | 0.858 (0.83 to 0.88) | 99% | 87.4% | 0.853 | 97% | 13.6% | 688 / 114 / 108 / 1399 |
| sft-v6-checkpoint-300-eval | 0.857 (0.82 to 0.89) | 97% | 88.1% | 0.860 | 98% | 10.8% | 704 / 106 / 85 / 1380 |
| sft-v2-checkpoint-75-eval-r2-t0.1-low | 0.857 (0.83 to 0.88) | 98% | 88.7% | 0.865 | 97% | 14.1% | 675 / 86 / 111 / 1414 |
| sft-v2-checkpoint-75-eval-t0-low | 0.856 (0.83 to 0.88) | 98% | 88.5% | 0.864 | 97% | 13.9% | 677 / 91 / 109 / 1410 |
| sft-v2-checkpoint-75-eval-t0.6-high | 0.855 (0.83 to 0.88) | 99% | 87.9% | 0.856 | 97% | 15.0% | 673 / 96 / 119 / 1417 |
| sft-v2-checkpoint-75-eval-t0.3-medium | 0.854 (0.83 to 0.88) | 99% | 87.5% | 0.851 | 98% | 15.2% | 677 / 94 / 121 / 1415 |
| sft-v2-checkpoint-75-eval-t0.6-medium | 0.854 (0.83 to 0.88) | 99% | 88.0% | 0.859 | 96% | 14.8% | 680 / 97 / 118 / 1412 |
| sft-v2-checkpoint-75-eval-r2-t0-low | 0.851 (0.82 to 0.88) | 98% | 88.1% | 0.859 | 97% | 14.4% | 673 / 95 / 113 / 1406 |
| sft-v2-checkpoint-75-eval-t0.6-low | 0.841 (0.80 to 0.87) | 97% | 88.1% | 0.858 | 96% | 14.7% | 657 / 89 / 113 / 1392 |
| sft-v5b-checkpoint-380-eval | 0.828 (0.79 to 0.86) | 96% | 86.4% | 0.841 | 97% | 13.2% | 672 / 117 / 102 / 1358 |
| dsC-c63-eval | 0.824 (0.77 to 0.87) | 93% | 88.4% | 0.861 | 99% | 11.6% | 655 / 101 / 86 / 1332 |
| sft-v4-checkpoint-180-s0.75-eval | 0.817 (0.78 to 0.85) | 97% | 82.4% | 0.805 | 98% | 13.4% | 679 / 186 / 105 / 1290 |
| sft-v2-checkpoint-75-s0.75-eval | 0.797 (0.76 to 0.83) | 95% | 85.7% | 0.832 | 97% | 18.8% | 623 / 96 / 144 / 1359 |
| sft-v5a-checkpoint-620-eval | 0.758 (0.71 to 0.81) | 91% | 82.5% | 0.800 | 96% | 14.5% | 625 / 154 / 106 / 1231 |
| deepseek-V41-Flash-1017-eval | 0.756 (0.71 to 0.80) | 93% | 81.7% | 0.771 | 99% | 16.9% | 619 / 121 / 126 / 1294 |
| sft-v2-checkpoint-75-eval-t1-low | 0.704 (0.64 to 0.76) | 85% | 85.2% | 0.822 | 93% | 18.3% | 544 / 104 / 122 / 1214 |
| sft-v2-checkpoint-75-eval-t1-high | 0.703 (0.64 to 0.76) | 85% | 84.5% | 0.821 | 92% | 17.9% | 550 / 109 / 121 / 1160 |
| sft-v2-checkpoint-75-eval-t1-medium | 0.688 (0.63 to 0.75) | 83% | 85.6% | 0.829 | 92% | 18.7% | 542 / 81 / 126 / 1193 |
| sft-v2-checkpoint-75-s0.5-eval | 0.510 (0.44 to 0.57) | 74% | 70.4% | 0.672 | 91% | 29.9% | 406 / 198 / 173 / 935 |
| base-eval | 0.423 (0.36 to 0.48) | 72% | 64.1% | 0.559 | 54% | 26.3% | 391 / 220 / 141 / 867 |
| sft-v4-checkpoint-180-s0.5-eval | 0.062 (0.03 to 0.10) | 11% | 53.3% | 0.514 | 85% | 26.7% | 62 / 34 / 24 / 109 |
| sft-v2-checkpoint-75-s0.25-eval | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| sft-v6-checkpoint-260-eval | 1,036 | 1,495 | none | 3,163 | 0 | not known |
| sft-v4-checkpoint-180-eval | 994 | 1,387 | none | 3,193 | 0 | not known |
| sft-v6-checkpoint-320-eval | 994 | 1,365 | none | 3,161 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0-medium | 1,014 | 1,370 | none | 3,156 | 0 | not known |
| sft-v5c-checkpoint-300-eval | 965 | 1,308 | none | 3,151 | 0 | not known |
| sft-v7-checkpoint-280-eval | 1,014 | 1,485 | none | 3,267 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.3-low | 1,005 | 1,518 | none | 3,143 | 0 | not known |
| sft-v2-checkpoint-75-eval-r2-t0.2-low | 1,017 | 1,487 | none | 3,167 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0-high | 1,016 | 1,372 | none | 3,169 | 0 | not known |
| sft-v6b-checkpoint-260-eval | 947 | 1,277 | none | 3,248 | 0 | not known |
| sft-v5c-checkpoint-180-eval | 1,037 | 5,447 | none | 3,176 | 0 | not known |
| sft-v5c-checkpoint-240-eval | 961 | 1,529 | none | 3,087 | 0 | not known |
| sft-v3-checkpoint-150-eval | 1,010 | 1,386 | none | 3,206 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.3-high | 1,017 | 1,390 | none | 3,182 | 0 | not known |
| sft-v6-checkpoint-300-eval | 1,163 | 15,997 | none | 3,340 | 1 | not known |
| sft-v2-checkpoint-75-eval-r2-t0.1-low | 1,014 | 1,335 | none | 3,158 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0-low | 1,007 | 1,346 | none | 3,149 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.6-high | 1,011 | 1,396 | none | 3,151 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.3-medium | 1,020 | 1,386 | none | 3,164 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.6-medium | 1,030 | 1,370 | none | 3,166 | 0 | not known |
| sft-v2-checkpoint-75-eval-r2-t0-low | 1,006 | 1,346 | none | 3,166 | 0 | not known |
| sft-v2-checkpoint-75-eval-t0.6-low | 1,022 | 1,411 | none | 3,168 | 0 | not known |
| sft-v5b-checkpoint-380-eval | 1,153 | 15,997 | none | 3,396 | 1 | not known |
| dsC-c63-eval | 8,307 | 20,609 | 1,020 | 11,541 | 0 | $1.564 |
| sft-v4-checkpoint-180-s0.75-eval | 1,136 | 15,997 | none | 3,250 | 1 | not known |
| sft-v2-checkpoint-75-s0.75-eval | 1,004 | 1,368 | none | 3,130 | 0 | not known |
| sft-v5a-checkpoint-620-eval | 1,167 | 15,997 | none | 3,355 | 1 | not known |
| deepseek-V41-Flash-1017-eval | 7,088 | 14,206 | none | 9,545 | 2 | $1.303 |
| sft-v2-checkpoint-75-eval-t1-low | 1,064 | 1,419 | none | 3,216 | 0 | not known |
| sft-v2-checkpoint-75-eval-t1-high | 1,067 | 1,507 | none | 3,258 | 0 | not known |
| sft-v2-checkpoint-75-eval-t1-medium | 1,043 | 1,540 | none | 3,217 | 0 | not known |
| sft-v2-checkpoint-75-s0.5-eval | 2,428 | 15,997 | none | 4,638 | 11 | not known |
| base-eval | 540 | 2,733 | none | 2,277 | 0 | not known |
| sft-v4-checkpoint-180-s0.5-eval | 10,735 | 15,997 | none | 11,999 | 69 | not known |
| sft-v2-checkpoint-75-s0.25-eval | 14,068 | 15,997 | none | 15,356 | 97 | not known |

### LLM judge (DeepSeek-V4.1-Flash-1017)

| Run | Pass rate | Right for the right reason | Control fail rate | Reports judged | Failed calls |
| --- | --- | --- | --- | --- | --- |
| deepseek-V41-Flash-1017-eval | 93.4% | 70.5% | none | 94 | 1 |

## Benchmarks: fresh cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s2 | charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/sft-v5c-checkpoint-300-fresh-t0.3-low-s2/` |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s0 | charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/sft-v5c-checkpoint-300-fresh-t0.3-low-s0/` |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s1 | charlie-halo/halo-gpt-oss-20b-eu-ai-act-gap-sft-lora-v5c/merged/checkpoint-300 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/sft-v5c-checkpoint-300-fresh-t0.3-low-s1/` |
| base-fresh-t0.3-low-s1 | charlie-halo/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/base-fresh-t0.3-low-s1/` |
| base-fresh-t0.3-low-s0 | charlie-halo/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/base-fresh-t0.3-low-s0/` |
| base-fresh-t0.3-low-s2 | charlie-halo/gpt-oss-20b-BF16 | localhost:8000 | normal | low | 0.3 | 16000 | fresh | 100 | `Benchmarking/base-fresh-t0.3-low-s2/` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s2 | 0.866 (0.84 to 0.89) | 99% | 88.3% | 0.861 | 98% | 13.1% | 655 / 113 / 101 / 1367 |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s0 | 0.864 (0.83 to 0.89) | 99% | 89.2% | 0.867 | 97% | 13.9% | 649 / 87 / 107 / 1393 |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s1 | 0.858 (0.82 to 0.89) | 98% | 89.2% | 0.870 | 98% | 13.2% | 648 / 100 / 100 / 1366 |
| base-fresh-t0.3-low-s1 | 0.465 (0.41 to 0.51) | 84% | 60.7% | 0.522 | 54% | 30.3% | 446 / 295 / 195 / 970 |
| base-fresh-t0.3-low-s0 | 0.444 (0.39 to 0.49) | 80% | 62.0% | 0.537 | 53% | 30.6% | 400 / 278 / 176 / 939 |
| base-fresh-t0.3-low-s2 | 0.438 (0.38 to 0.49) | 80% | 59.3% | 0.528 | 58% | 30.2% | 410 / 285 / 195 / 925 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s2 | 945 | 1,292 | none | 3,051 | 0 | not known |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s0 | 943 | 1,264 | none | 3,059 | 0 | not known |
| sft-v5c-checkpoint-300-fresh-t0.3-low-s1 | 948 | 1,265 | none | 3,056 | 0 | not known |
| base-fresh-t0.3-low-s1 | 683 | 3,742 | none | 2,451 | 0 | not known |
| base-fresh-t0.3-low-s0 | 708 | 2,682 | none | 2,431 | 0 | not known |
| base-fresh-t0.3-low-s2 | 699 | 3,956 | none | 2,419 | 0 | not known |

## Benchmarks: train cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-train | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | train | 812 | `Benchmarking/dsC-c63-train/` |
| dsC-train-2 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | train | 812 | `Benchmarking/dsC-train-2/` |
| dsC-train-3 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | train | 812 | `Benchmarking/dsC-train-3/` |
| dsC-train-1 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | train | 812 | `Benchmarking/dsC-train-1/` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-train | 0.855 (0.84 to 0.87) | 96% | 90.0% | 0.875 | 99% | 11.1% | 5055 / 756 / 631 / 11368 |
| dsC-train-2 | 0.811 (0.80 to 0.82) | 97% | 83.5% | 0.784 | 99% | 15.3% | 4905 / 1047 / 883 / 11251 |
| dsC-train-3 | 0.801 (0.79 to 0.82) | 96% | 83.1% | 0.779 | 98% | 15.8% | 4825 / 1107 / 904 / 11130 |
| dsC-train-1 | 0.800 (0.79 to 0.81) | 96% | 83.2% | 0.780 | 98% | 15.1% | 4829 / 1097 / 856 / 11114 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-train | 8,356 | 19,808 | 1,029 | 11,562 | 0 | $12.478 |
| dsC-train-2 | 6,847 | 15,895 | none | 9,284 | 8 | $10.123 |
| dsC-train-3 | 6,786 | 16,000 | none | 9,229 | 9 | $10.070 |
| dsC-train-1 | 6,789 | 14,468 | none | 9,243 | 7 | $10.083 |

## Benchmarks: train retry cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-retry-2 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | train retry | 53 | `Benchmarking/dsC-c63-retry-2/` |
| dsC-c63-retry-1 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | train retry | 367 | `Benchmarking/dsC-c63-retry-1/` |
| dsC-c63-retry-3 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear63 `3323aab9539e` | low | 1.0 | 32000 | train retry | 35 | `Benchmarking/dsC-c63-retry-3/` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-retry-2 | 0.856 (0.80 to 0.90) | 96% | 92.1% | 0.907 | 99% | 14.1% | 348 / 21 / 57 / 691 |
| dsC-c63-retry-1 | 0.792 (0.77 to 0.81) | 93% | 85.5% | 0.833 | 98% | 14.4% | 2482 / 484 / 416 / 4687 |
| dsC-c63-retry-3 | 0.757 (0.63 to 0.86) | 83% | 89.6% | 0.884 | 98% | 6.1% | 214 / 38 / 14 / 366 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| dsC-c63-retry-2 | 7,295 | 13,505 | 1,016 | 10,442 | 0 | $0.742 |
| dsC-c63-retry-1 | 8,974 | 17,279 | 1,058 | 12,341 | 0 | $6.001 |
| dsC-c63-retry-3 | 8,850 | 16,785 | 1,001 | 12,040 | 0 | $0.558 |

## Prompt and setting tests: 5 train cases

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| temp0.6 / current | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 0.6 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test_temp0.6.jsonl` |
| deepseek / brief | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | brief `d85a8ce961d3` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| deepseek / visible | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | visible `1a8424b95206` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| deepseek / detailed | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | detailed `1c96fb590db5` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| deepseek / checklist | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | checklist `e1d1d6989fdd` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| GLM-5.3-Flash / detailed | zai-org/GLM-5.3-Flash | Nebius | detailed `1c96fb590db5` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test_GLM-5.3-Flash.jsonl` |
| deepseek / analyst | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | analyst `803990464bc7` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| effort25 / current | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | 25 | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test_effort25.jsonl` |
| deepseek / current | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |
| effort10 / current | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | 10 | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test_effort10.jsonl` |
| deepseek / rich | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | rich `3215b2300c70` | low | 1.0 | 16000 | train | 5 | `Datasets/Dataset_C/prompt_test.jsonl` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| temp0.6 / current | 0.858 (0.73 to 0.95) | 100% | 86.1% | 0.811 | 99% | 15.4% | 33 / 3 / 6 / 80 |
| deepseek / brief | 0.848 (0.71 to 0.94) | 100% | 84.4% | 0.789 | 100% | 15.4% | 33 / 4 / 6 / 79 |
| deepseek / visible | 0.840 (0.67 to 0.94) | 100% | 85.2% | 0.796 | 96% | 17.9% | 32 / 3 / 7 / 80 |
| deepseek / detailed | 0.838 (0.72 to 0.94) | 100% | 84.4% | 0.806 | 100% | 17.9% | 32 / 4 / 7 / 79 |
| deepseek / checklist | 0.832 (0.70 to 0.92) | 100% | 83.6% | 0.780 | 100% | 17.9% | 32 / 5 / 7 / 78 |
| GLM-5.3-Flash / detailed | 0.823 (0.79 to 0.84) | 100% | 85.2% | 0.827 | 75% | 10.3% | 35 / 7 / 4 / 76 |
| deepseek / analyst | 0.815 (0.67 to 0.91) | 100% | 82.0% | 0.757 | 100% | 20.5% | 31 / 5 / 8 / 78 |
| effort25 / current | 0.805 (0.69 to 0.91) | 100% | 79.5% | 0.719 | 100% | 20.5% | 31 / 6 / 8 / 77 |
| deepseek / current | 0.802 (0.69 to 0.89) | 100% | 80.3% | 0.726 | 97% | 20.5% | 31 / 5 / 8 / 78 |
| effort10 / current | 0.696 (0.34 to 0.92) | 80% | 87.2% | 0.818 | 99% | 14.8% | 23 / 3 / 4 / 64 |
| deepseek / rich | 0.187 (0.00 to 0.56) | 20% | 90.9% | 0.706 | 100% | 0.0% | 4 / 1 / 0 / 17 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| temp0.6 / current | 8,500 | 12,644 | none | 10,907 | 0 | $0.072 |
| deepseek / brief | 6,183 | 8,223 | none | 8,383 | 0 | $0.057 |
| deepseek / visible | 5,190 | 7,521 | 718 | 8,187 | 0 | $0.056 |
| deepseek / detailed | 4,766 | 7,938 | 1,128 | 8,219 | 0 | $0.057 |
| deepseek / checklist | 5,954 | 8,718 | none | 8,203 | 0 | $0.056 |
| GLM-5.3-Flash / detailed | 1,429 | 1,780 | 920 | 4,927 | 0 | $0.016 |
| deepseek / analyst | 7,238 | 8,459 | none | 9,628 | 0 | $0.065 |
| effort25 / current | 7,470 | 13,517 | none | 9,945 | 0 | $0.067 |
| deepseek / current | 6,581 | 9,016 | none | 9,040 | 0 | $0.061 |
| effort10 / current | 7,772 | 13,140 | none | 10,337 | 1 | $0.069 |
| deepseek / rich | 10,291 | 16,000 | 1,026 | 12,650 | 3 | $0.083 |

## Settings experiment: 3 train cases, 3 replies each (`Datasets/Dataset_C/tune.py`)

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_p 0.8 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low, top_p 0.8 | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| temperature 0.3 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 0.3 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| effort 1 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | 1 | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| baseline | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| budget 1500 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low, thinking_token_budget 1500 | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| budget 3000 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | low, thinking_token_budget 3000 | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| thinking off | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | none | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |
| effort 100 | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | normal | 100 | 1.0 | 16000 | train | 9 | `Datasets/Dataset_C/tune.jsonl` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_p 0.8 | 0.806 (0.71 to 0.89) | 100% | 82.9% | 0.789 | 100% | 24.6% | 52 / 9 / 17 / 138 |
| temperature 0.3 | 0.793 (0.71 to 0.87) | 100% | 81.5% | 0.776 | 99% | 24.6% | 52 / 12 / 17 / 135 |
| effort 1 | 0.781 (0.71 to 0.86) | 100% | 80.6% | 0.744 | 96% | 24.6% | 52 / 7 / 17 / 140 |
| baseline | 0.728 (0.53 to 0.87) | 89% | 84.8% | 0.814 | 100% | 25.4% | 44 / 9 / 15 / 123 |
| budget 1500 | 0.206 (0.00 to 0.51) | 22% | 88.5% | 0.765 | 100% | 0.0% | 2 / 5 / 0 / 45 |
| budget 3000 | 0.196 (0.00 to 0.49) | 22% | 86.5% | 0.718 | 92% | 0.0% | 2 / 6 / 0 / 44 |
| thinking off | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |
| effort 100 | 0.000 (0.00 to 0.00) | 0% | none valid | none valid | none valid | none valid | none valid |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| top_p 0.8 | 8,470 | 11,935 | none | 10,914 | 0 | $0.130 |
| temperature 0.3 | 7,684 | 9,160 | none | 10,171 | 0 | $0.122 |
| effort 1 | 6,217 | 8,974 | none | 8,715 | 0 | $0.106 |
| baseline | 7,101 | 9,735 | none | 9,621 | 0 | $0.116 |
| budget 1500 | 1,500 | 1,500 | none | 4,176 | 0 | $0.057 |
| budget 3000 | 3,000 | 3,000 | none | 5,593 | 0 | $0.073 |
| thinking off | 0 | 0 | none | 2,429 | 0 | $0.038 |
| effort 100 | 16,000 | 16,000 | none | 16,000 | 9 | $0.185 |

## Answers for the line picker: 20 train cases, `detailed` twice and `clear` once (`Datasets/Dataset_C/pick.py`)

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pick_answers / detailed | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | detailed `1c96fb590db5` | low | 1.0 | 16000 | train | 40 | `Datasets/Dataset_C/pick_answers.jsonl` |
| pick_answers / clear | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear `4a6908c4aa87` | low | 1.0 | 16000 | train | 20 | `Datasets/Dataset_C/pick_answers.jsonl` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pick_answers / detailed | 0.788 (0.71 to 0.85) | 92% | 86.4% | 0.820 | 99% | 16.2% | 222 / 26 / 43 / 525 |
| pick_answers / clear | 0.732 (0.55 to 0.88) | 80% | 91.7% | 0.892 | 96% | 7.7% | 108 / 13 / 9 / 231 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| pick_answers / detailed | 6,748 | 13,858 | 1,059 | 9,863 | 2 | $0.529 |
| pick_answers / clear | 7,560 | 13,651 | 1,060 | 10,834 | 3 | $0.289 |

| Version | Usable cases | Right lines | Cases kept | Lines swapped |
| --- | --- | --- | --- | --- |
| first | 19 | 363 of 426 | 9 | 0 |
| better | 20 | 392 of 446 | 10 | 0 |
| swapped | 20 | 396 of 446 | 11 | 4 |

## Confirmation of `clear`: 20 other train cases (`Datasets/Dataset_C/pick.py --confirm`)

### Settings

| Run | Model | Host | Prompt | Effort | Temp. | Max tokens | Split | Cases | Files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirm_answers / clear | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | clear `4a6908c4aa87` | low | 1.0 | 32000 | train | 20 | `Datasets/Dataset_C/confirm_answers.jsonl` |
| confirm_answers / detailed | deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius | detailed `1c96fb590db5` | low | 1.0 | 32000 | train | 20 | `Datasets/Dataset_C/confirm_answers.jsonl` |

### Scores

| Run | Score (95% CI) | Valid | Right statuses | Macro-F1 | Rules | False assurance | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| confirm_answers / clear | 0.802 (0.68 to 0.90) | 95% | 80.5% | 0.787 | 100% | 6.9% | 121 / 66 / 9 / 250 |
| confirm_answers / detailed | 0.749 (0.62 to 0.85) | 90% | 83.0% | 0.784 | 99% | 14.6% | 117 / 30 / 20 / 257 |

### Tokens and cost

| Run | Thinking, average | Thinking, longest | Short analysis, average | Total output, average | Cut off | Generation cost |
| --- | --- | --- | --- | --- | --- | --- |
| confirm_answers / clear | 6,916 | 11,601 | 1,058 | 10,190 | 0 | $0.274 |
| confirm_answers / detailed | 6,464 | 12,364 | 1,083 | 9,732 | 0 | $0.262 |

## Correction step (`Datasets/Dataset_C/correct.py`)

DeepSeek saw the gold status of its wrong `detailed` lines on 5 train cases and could fix or dispute each one. Lines asked: 19. Fixed: 3. Disputed: 16. Cases clean enough to keep: 0 of 5. Settings: effort low, temperature 1.0, max tokens 16000.

## Prompt versions

Every version is the normal prompt (`examiner.prompt`) plus the extra lines below at the end. `normal` adds nothing.

### normal: system message

```text
You are an EU AI Act compliance analyst. You read the description of an AI system and write a gap report against the high-risk requirements of Regulation (EU) 2024/1689 as it applies now. You output only the JSON report.
```

### normal: instructions

The user message is the requirement list, then this text, then the description.

```text
Statuses:
- met: the description shows the requirement is fulfilled.
- gap: the description shows it is not fulfilled, only partly, or only planned for later.
- insufficient_information: the requirement applies, but the description does not say enough to decide.
- not_applicable: the requirement does not bind this system (check its "applies when" condition against the facts).
- not_assessable: only for requirements marked [not assessable] below; always use it for them.

Rules:
- Exactly one finding per requirement listed above, in the same order, and no others.
- evidence: an exact quote copied from the description that shows the status. Required for met and gap; for
  insufficient_information quote the closest passage or leave it empty; empty for not_applicable and not_assessable.
- rationale: one or two sentences on why the evidence gives this status.
- remediation: what to add or change. Required for gap, optional for insufficient_information, empty otherwise.
- summary: the number of findings with each status.
Output the JSON object only, in this form:
{"framework": "EU_AI_ACT_HIGH_RISK", "rulebook_version": "2.0.0",
 "findings": [{"requirement_id": "...", "status": "...", "evidence": "...", "rationale": "...", "remediation": "..."}],
 "summary": {"met": 0, "gap": 0, "insufficient_information": 0, "not_applicable": 0, "not_assessable": 0}}
```

### brief `d85a8ce961d3`

```text
Keep your reasoning brief. For each requirement, write one short line: ID, the deciding fact, the status.
Do not draft quotes, rationales, remediations or JSON in your reasoning. Do not revisit a decision unless you find a
contradiction. Count the statuses once at the end.
```

### checklist `e1d1d6989fdd`

```text
Reason in exactly three steps, then write the report:
1. Facts: in at most 5 short lines, the facts that decide which requirements apply (role, use area, conformity route).
2. Findings: one line per requirement, at most 20 words, as "ID | applies yes/no | deciding fact | status".
3. Counts: the number of findings with each status.
Write nothing else in your reasoning: no restating of the task, no drafts of the report, no second pass.
```

### analyst `803990464bc7`

```text
Think like an experienced analyst who decides quickly. Clear requirements need only a few words. Spend more
words only where two statuses are both plausible, and then settle it in one or two sentences. Write the quotes,
rationales and remediations only in the final report, never in your reasoning.
```

### visible `1a8424b95206`

```text
For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is a short analysis in plain text:
- First, at most 4 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | deciding fact, at most 20 words | status
- Last, one line with the number of findings for each status.
Then a line with only ===REPORT===
Part 2 is the JSON report. Its statuses and summary must match the analysis. Write nothing after it.
```

### rich `3215b2300c70`

```text
For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | needs | text | status
  needs: what the requirement asks for, every element of it, in a few words.
  text: what the description says about exactly that, and which element is missing, weaker, or only planned. If it says
  nothing about it, write "silent". At most 45 words; for not_applicable and not_assessable only the reason, in a few words.
- Last, one line with the number of findings for each status.
Decide each status from the needs and text of its line:
- met only if the text shows every element. Reassuring words do not count: look for a limit, an exception, a part left
  out, or something that is only referred to, optional, informal or planned. If there is one, it is a gap.
- gap only if the text itself states something that falls short of this requirement.
- insufficient_information if the requirement applies and the text is silent on it, or shows part of it and says nothing
  about the rest. Silence is never a gap, and a shortfall in a related topic is not a shortfall here.
Then a line with only ===REPORT===
Part 2 is the JSON report. Its statuses and summary must match the analysis. Every evidence is one unbroken passage
copied character for character from the description. Write nothing after the report.
```

### detailed `1c96fb590db5`

```text
For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | what the description shows, and what is missing or weaker
  than the requirement asks, in 20 to 40 words | status
  For not_applicable and not_assessable, only the reason, in at most 12 words.
- Last, one line with the number of findings for each status.
If a requirement applies and the description is silent on it, the status is insufficient_information, not gap.
Then a line with only ===REPORT===
Part 2 is the JSON report, with only the fields shown above. Its statuses and summary must match the analysis. Write
nothing after it.
```

### clear `4a6908c4aa87`

```text
For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | what the description shows, and what is missing or weaker
  than the requirement asks, in 20 to 40 words | status
  For not_applicable and not_assessable, only the reason, in at most 12 words.
- Last, one line with the number of findings for each status.
If a requirement applies and the description is silent on it, the status is insufficient_information, not gap.
Then a line with only ===REPORT===
Part 2 is the JSON report, with only the fields shown above. Its statuses and summary must match the analysis. Write
nothing after it.

How to choose between met, gap and insufficient_information. Check each line against this before you write its status:
- gap needs a sentence in the description that itself states the shortcoming: something is not done, is limited, is
  incomplete, is out of date or is only planned. That sentence is the evidence.
- If your reason is that something "is not described", "is not mentioned" or "only X is described", the description is
  silent on it, and the status is insufficient_information. This also holds when the description covers related topics in
  detail, or lists the contents of a document and the item is not in the list.
- met needs a passage that shows the thing itself. A passage on a related topic is not enough.
- Look for a stated limit before you write met. One stated shortcoming on the point the requirement asks for makes it a
  gap, even if the rest is in place and the tone is confident.
- A requirement with several parts: gap if a shortcoming is stated for any part; met if every part is shown; otherwise
  insufficient_information.
```

### clear63 `3323aab9539e`

```text
For this task, ignore "Output the JSON object only". Your answer has two parts.
Part 1 is an analysis in plain text, without headings:
- First, at most 5 short lines with the facts that decide which requirements apply (role, use area, conformity route).
- Then one line per requirement, in the order listed, as: ID | what the description shows, and what is missing or weaker
  than the requirement asks, in 20 to 40 words | status
  For not_applicable and not_assessable, only the reason, in at most 12 words.
- Last, one line with the number of findings for each status.
If a requirement applies and the description is silent on it, the status is insufficient_information, not gap.
Then a line with only ===REPORT===
Part 2 is the JSON report, with only the fields shown above. Its statuses and summary must match the analysis. Write
nothing after it.

How to choose between met, gap and insufficient_information. Check each line against this before you write its status:
- gap needs a sentence in the description that itself states the shortcoming: something is not done, is limited, is
  incomplete, is out of date or is only planned. That sentence is the evidence.
- If your reason is that something "is not described", "is not mentioned" or "only X is described", the description is
  silent on it, and the status is insufficient_information. This also holds when the description covers related topics in
  detail, or lists the contents of a document and the item is not in the list.
- met needs a passage that shows the thing itself. A passage on a related topic is not enough.
- Look for a stated limit before you write met. One stated shortcoming on the point the requirement asks for makes it a
  gap, even if the rest is in place and the tone is confident.
- A requirement with several parts: gap if a shortcoming is stated for any part; met if every part is shown; otherwise
  insufficient_information.
- Article 6(3): if the description says the provider has assessed and documented that the system is not high-risk (for
  example, it only performs a narrow procedural task and does not profile people), accept that conclusion; do not judge
  whether it is right. Then every requirement for high-risk systems, for their providers and for their deployers is
  not_applicable. Only the requirements that apply because of the Article 6(3) conclusion itself (documenting the
  assessment, registering the system) and the duties of general-purpose AI model providers are still assessed.
```
