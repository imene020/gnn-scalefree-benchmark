# Cora vs synthetic twins

| Structure | Edges | Avg degree | Max degree | Edge homophily | Tail exponent | Degree ≤ 2 |
|---|---|---|---|---|---|---|
| cora_real | 5278 | 3.90 | 168 | 0.810 | 2.64 | 0.39 |
| twin_sbm | 5422 | 4.00 | 17 | 0.816 | 3.16 | 0.30 |
| twin_pref_attachment | 5413 | 4.00 | 110 | 0.815 | 2.59 | 0.49 |

| Structure | Model | Accuracy | Acc. degree ≤ 2 | Acc. degree ≥ 6 |
|---|---|---|---|---|
| cora_real | gcn | 0.852 | 0.828 | 0.845 |
| cora_real | gin | 0.790 | 0.739 | 0.823 |
| cora_real | mlp | 0.687 | 0.683 | 0.695 |
| cora_real | sage | 0.845 | 0.817 | 0.855 |
| twin_pref_attachment | gcn | 0.905 | 0.862 | 0.984 |
| twin_pref_attachment | gin | 0.838 | 0.793 | 0.947 |
| twin_pref_attachment | mlp | 0.687 | 0.674 | 0.673 |
| twin_pref_attachment | sage | 0.914 | 0.879 | 0.979 |
| twin_sbm | gcn | 0.883 | 0.747 | 0.992 |
| twin_sbm | gin | 0.779 | 0.616 | 0.937 |
| twin_sbm | mlp | 0.687 | 0.607 | 0.791 |
| twin_sbm | sage | 0.877 | 0.747 | 0.984 |
