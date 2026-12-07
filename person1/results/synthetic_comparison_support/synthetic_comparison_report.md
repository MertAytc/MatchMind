# Real vs synthetic diagnostics

Real training data was compared with Student 1 synthetic samples. Test data was not used.

| Method | Real rows | Synthetic rows | Shared features | Mean |Δ correlation| | Max |Δ correlation| |
|---|---:|---:|---:|---:|---:|
| smotenc | 50365 | 15905 | 36 | 0.1248 | 0.4799 |
| ctgan | 50365 | 50365 | 36 | 0.1188 | 0.6770 |

Distribution plots show the shared numeric features. Correlation heatmaps use absolute Pearson-correlation differences. The charts limit only the display range to joint 1st–99th percentiles; source values are not removed.
