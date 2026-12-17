# Algorithm

## Pseudocode

```
Input:  question set Q (|Q| = n), models M (|M| = m), summarizers S (|S| = s), metrics K (|K| = k)
Output: responses, summaries, per-query scores, statistics

1.  for each model j in M, in parallel:                    # one thread per provider
2.      for each question q in Q:
3.          wait until the provider's minimum spacing has passed
4.          a[q][j] <- request_answer(j, q, system_prompt, T = 0.2, max_tokens = 512)
5.          append a[q][j] (or the error) to responses.csv
6.  for each question q in Q:
7.      B[q] <- concatenate labeled successful answers a[q][*]
8.      for each summarizer t in S:
9.          y[q][t] <- t(B[q])                             # LexRank, Luhn, LSA, BART, Gemini
10.         append y[q][t] to summaries.csv
11. for each metric k in K:
12.     for each q:  score(q, a[q][j])           for all j            # query_to_answer
13.                  score(a[q][i], a[q][j])     for all i < j        # answer_to_answer
14.                  score(q, y[q][t])           for all t            # query_to_summary
15.                  score(B[q], y[q][t])        for all t            # summary_to_source_block
16. compute mean, SD, 95% CI per group
17. compute paired t, Wilcoxon, Holm, mean-difference CI, paired d per family
```

## Complexity

With n questions, m models, s summarizers and k metrics:

| Stage | Work |
|---|---|
| Answer generation | n·m API calls. Running providers in parallel reduces wall-clock time to roughly the slowest provider's n requests (including its spacing interval), instead of the sum over all providers. |
| Summarization | n·s summaries; the LLM summarizer adds n API calls. |
| Scoring | n·(m + m(m−1)/2 + 2s) text pairs per metric, so O(n·(m² + s)·k) similarity computations. |
| Statistics | O(n) per group; paired tests over m(m−1)/2 provider pairs and s(s−1)/2 summarizer pairs per family. |

For this study (n = 210, m = 3, s = 5, k = 3): 630 answer calls, 1,050 summaries (210 Gemini summary calls), and 210 × (3 + 3 + 10) = 3,360 text pairs per metric.
