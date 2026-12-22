## Test set comparison

| model | test P | test R | test F1 | macro F1 | strict F1 | invalid transitions | parameters (M) | train min |
|---|---|---|---|---|---|---|---|---|
| Lookup (most frequent tag) | 0.6891 | 0.7294 | 0.7087 | 0.5698 | 0.7193 | 1257.0000 | 0.0000 | 0.0000 |
| BiLSTM + softmax | 0.8360 | 0.8351 | 0.8356 | 0.6354 | 0.8414 | 262.0000 | 2.0579 | 7.3217 |
| BiLSTM + CRF | 0.8539 | 0.8449 | 0.8494 | 0.6519 | 0.8494 | 0.0000 | 2.0582 | 26.3717 |
| DistilBERT + softmax | 0.8463 | 0.8570 | 0.8516 | 0.6624 | 0.8561 | 188.0000 | 65.2040 | 5.0150 |
| DistilBERT + CRF | 0.8653 | 0.8577 | 0.8615 | 0.6783 | 0.8615 | 0.0000 | 65.2043 | 10.8050 |
| BERT-base + softmax | 0.8505 | 0.8584 | 0.8544 | 0.6586 | 0.8586 | 197.0000 | 107.7328 | 9.6083 |
| BERT-base + CRF | 0.8661 | 0.8592 | 0.8627 | 0.6894 | 0.8627 | 0.0000 | 108.3237 | 16.2583 |

## Test F1 per entity type

| model | geo | tim | org | per | gpe | art | eve | nat |
|---|---|---|---|---|---|---|---|---|
| Lookup (most frequent tag) | 0.8019 | 0.6971 | 0.4770 | 0.5872 | 0.9453 | 0.2041 | 0.4865 | 0.3590 |
| BiLSTM + softmax | 0.8742 | 0.8827 | 0.6904 | 0.7614 | 0.9553 | 0.0541 | 0.4651 | 0.4000 |
| BiLSTM + CRF | 0.8836 | 0.8988 | 0.7201 | 0.7758 | 0.9551 | 0.0541 | 0.5143 | 0.4138 |
| DistilBERT + softmax | 0.8867 | 0.8957 | 0.7211 | 0.7896 | 0.9589 | 0.2500 | 0.4444 | 0.3529 |
| DistilBERT + CRF | 0.8898 | 0.9086 | 0.7414 | 0.8040 | 0.9582 | 0.1923 | 0.5789 | 0.3529 |
| BERT-base + softmax | 0.8878 | 0.8983 | 0.7368 | 0.7888 | 0.9566 | 0.1587 | 0.4783 | 0.3636 |
| BERT-base + CRF | 0.8911 | 0.9043 | 0.7482 | 0.8070 | 0.9573 | 0.2143 | 0.5263 | 0.4667 |

## Entity-level error types

| model | correct | type | boundary | type_boundary | missed | spurious | errors |
|---|---|---|---|---|---|---|---|
| Lookup (most frequent tag) | 7752 | 576 | 1071 | 344 | 1339 | 294 | 3624 |
| BiLSTM + softmax | 9209 | 614 | 521 | 232 | 506 | 279 | 2152 |
| BiLSTM + CRF | 9363 | 637 | 491 | 210 | 381 | 284 | 2003 |
| DistilBERT + softmax | 9467 | 627 | 487 | 204 | 297 | 268 | 1883 |
| DistilBERT + CRF | 9505 | 658 | 470 | 193 | 256 | 214 | 1791 |
| BERT-base + softmax | 9475 | 603 | 493 | 196 | 315 | 246 | 1853 |
| BERT-base + CRF | 9522 | 666 | 463 | 181 | 250 | 224 | 1784 |

## LLM zero-shot vs fine-tuned models (300 test sentences)

| model | F1 | macro F1 | F1 ignoring type | F1 overlapping span | tokens | API min |
|---|---|---|---|---|---|---|
| Lookup (most frequent tag) | 0.7125 | 0.4976 | 0.7813 | 0.8241 | nan | nan |
| gemini-3.5-flash-lite (zero-shot) | 0.6759 | 0.5387 | 0.8053 | 0.7894 | 35047.0000 | 1.2141 |
| gemini-3.8-flash (zero-shot) | 0.7207 | 0.5672 | 0.8241 | 0.8215 | 71579.0000 | 24.4917 |
| BiLSTM + CRF | 0.8447 | 0.5971 | 0.9081 | 0.8896 | nan | nan |
| DistilBERT + softmax | 0.8380 | 0.5911 | 0.9047 | 0.8876 | nan | nan |
| DistilBERT + CRF | 0.8515 | 0.6010 | 0.9135 | 0.9017 | nan | nan |
| BERT-base + CRF | 0.8505 | 0.5258 | 0.9127 | 0.9021 | nan | nan |
