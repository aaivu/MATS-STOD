# Terminology method comparison

| method | chrF++ | BLEU | COMET | xCOMET | term F1 | resolution P | resolution R | false maps | recovery R | target accuracy | term calls | cache hits | tokens in | tokens out | term latency s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_exact | 70.0709 | 24.8925 |  | 0.7742 |  |  |  |  |  |  | 14 | 13 | 5981 | 3332 | 1.657198 |
| python_scan | 70.9782 | 25.6236 |  | 0.7742 |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0.005469 |
| llm_lookup_form | 70.0709 | 24.8925 |  | 0.7742 |  |  |  |  |  |  | 14 | 14 | 5981 | 3332 | 0.009556 |
| hybrid | 70.9782 | 25.6236 |  | 0.7742 |  |  |  |  |  |  | 14 | 14 | 5981 | 3332 | 0.01539 |
