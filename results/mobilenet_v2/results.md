# Results

Backbone: mobilenet_v2 (frozen, ImageNet). Celeb-DF test split (n = 100 videos). Mean ± sample std over seeds. 'temporal params' excludes the shared 1280→16 projection (20,496 params). 'thr' = decision threshold tuned for F1 on the validation split.

| model | seeds | temporal params | sec/epoch | val AUC | test AUC | test acc@0.5 | test bacc@0.5 | test F1@0.5 | test acc@thr | test F1@thr |
|---|---|---|---|---|---|---|---|---|---|---|
| qlstm_h16 | 3 | 501 | 103.9 | 0.846 ± 0.008 | 0.851 ± 0.007 | 0.750 ± 0.010 | 0.764 ± 0.014 | 0.777 ± 0.008 | 0.760 ± 0.020 | 0.803 ± 0.024 |
| gru_h16 | 3 | 1649 | 0.8 | 0.848 ± 0.007 | 0.866 ± 0.022 | 0.777 ± 0.035 | 0.777 ± 0.020 | 0.809 ± 0.045 | 0.763 ± 0.021 | 0.815 ± 0.027 |
| lstm_h16 | 3 | 2193 | 0.7 | 0.845 ± 0.006 | 0.826 ± 0.029 | 0.750 ± 0.026 | 0.763 ± 0.004 | 0.776 ± 0.045 | 0.760 ± 0.017 | 0.802 ± 0.023 |
| lstm_h6 | 3 | 583 | 0.8 | 0.837 ± 0.006 | 0.854 ± 0.033 | 0.767 ± 0.025 | 0.781 ± 0.008 | 0.791 ± 0.038 | 0.773 ± 0.006 | 0.820 ± 0.013 |
