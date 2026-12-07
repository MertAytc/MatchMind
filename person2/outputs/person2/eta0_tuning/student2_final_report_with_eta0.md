# Student 2 — Final Modeling and Verification Report

## Scope and execution

Only Person 2 responsibilities were executed: data/readiness validation, leakage-aware Perceptron and CatBoost pipelines, fold-level imputation, expanding-window cross-validation, sequential Optuna tuning, and one final holdout evaluation after CV model selection. Person 3 models were not implemented. Original project data and source scripts were not overwritten.

Runtime: Python 3.12.10 on Windows-11-10.0.26300-SP0. The isolated project environment is `.venv-person2`; packages: CatBoost 1.2.10, Optuna 5.1.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, PyArrow 26.0.1. CPU training was used; Optuna was sequential (`n_jobs=1`).

## Data and features

Bet365 train has 50,365 rows and 43 columns; test has 12,592 rows. The supervised target is `target` with train distribution {'Away Win': 15500, 'Draw': 12775, 'Home Win': 22090}. There are 36 model features (25 numeric, 11 categorical). `match_id`, kickoff timestamps, bookkeeping columns, and target are excluded. Train/test IDs are unique and do not overlap; verified split masks align with the original train/test row order and observed/missing cells.

The original train and test masks are retained. Mean/KNN/Iterative imputers are fitted inside each CV training fold and only transform its validation fold. Numeric KNN/Iterative scaling is fitted on the fold training rows. Observed cells are preserved by mask-gated assignment. Test imputation is fitted on full train only after CV model/method selection. The six verified data files have 50,365 train rows and 12,592 test rows, 43 columns each, zero missing/infinite values, zero duplicate rows and zero duplicate `match_id`. Method datasets have identical row order, IDs, targets and schemas; train/test IDs have zero overlap (21 automated checks passed).

Model features (36 total): `home_last`, `home_mean`, `home_std`, `home_min`, `home_max`, `draw_last`, `draw_mean`, `draw_std`, `draw_min`, `draw_max`, `away_last`, `away_mean`, `away_std`, `away_min`, `away_max`, `odds_record_count`, `home_open`, `draw_open`, `away_open`, `home_change`, `home_change_pct`, `draw_change`, `draw_change_pct`, `away_change`, `away_change_pct`, `opening_favorite`, `last_favorite`, `favorite_changed`, `home_movement_direction`, `draw_movement_direction`, `away_movement_direction`, `home_open_odds_band`, `draw_open_odds_band`, `away_open_odds_band`, `opening_favorite_odds_band`, `last_favorite_odds_band`.

## Validation design and leakage safeguards

Five expanding-window chronological folds were used. Every training window ends before its validation window begins; all three target classes occur in all train and validation folds. See `results/fold_date_ranges.csv` and `results/fold_membership.csv`. The same fold boundaries, target, feature list, and metrics were used for each imputation method. Test was not used for Optuna or model selection; it was loaded only after the CV selection was persisted.

Preprocessing safeguards: Perceptron uses a scikit-learn Pipeline with fold-fitted ColumnTransformer (StandardScaler for numeric and OneHotEncoder for categorical). CatBoost uses native categorical columns as strings with an explicit missing sentinel; no OHE is applied. CatBoost CV and Optuna validation folds are not used to fit preprocessing. Upstream `step3_feature_engineering.py` sets `prediction_time = kickoff_utc - 5 minutes`, filters odds by `ts_utc <= prediction_time` and pre-match/open phase, and checks latest odds do not exceed the cutoff; `kickoff_utc`, `prediction_time`, and odds event timestamps are excluded from the feature set. This supports no future-odds leakage in the source feature logic.

## Cross-validation results

The selected combination is **catboost + mean**, selected by mean five-fold temporal CV macro-F1 = **0.4178**. Per-model/method mean and standard deviation for all metrics are in `results/cv_summary_mean_std.csv`; fold-level values are in `results/cv_fold_results.csv` and `results/perceptron_cv_fold_metrics.csv` / `results/catboost_cv_fold_metrics.csv`.

| Metric | Temporal CV mean ± std | Holdout test |
|---|---:|---:|
| Accuracy | 0.5133 ± 0.0119 | 0.5133 |
| Macro-F1 | 0.4178 ± 0.0055 | 0.4097 |

All model/imputation CV macro-F1 comparisons (mean CV score after Optuna selection is a tuning estimate and can be optimistic; final holdout remains the final generalization check):

| Model | Imputation | Mean macro-F1 | Std |
|---|---|---:|---:|
| catboost | iterative | 0.4122 | 0.0071 |
| catboost | knn | 0.4128 | 0.0073 |
| catboost | mean | 0.4178 | 0.0055 |
| perceptron | iterative | 0.3808 | 0.0298 |
| perceptron | knn | 0.3622 | 0.0530 |
| perceptron | mean | 0.3692 | 0.0149 |

Optuna completed 60 trials total ({'iterative': 20, 'knn': 20, 'mean': 20}). The best trial per method:

| method | number | value | params_iterations | params_depth | params_learning_rate | params_l2_leaf_reg | params_random_strength |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iterative | 19 | 0.412184 | 400 | 7 | 0.0880692 | 1.65882 | 0.366475 |
| knn | 15 | 0.41282 | 400 | 6 | 0.113919 | 1.47575 | 0.641054 |
| mean | 19 | 0.41781 | 500 | 7 | 0.114903 | 1.45125 | 0.893723 |


## One-time final holdout results

The selected model/method was fit on full train and evaluated once on untouched holdout test. No further model selection was performed using test metrics.

| Metric | Value |
|---|---:|
| accuracy | 0.5133 |
| precision_macro | 0.4499 |
| recall_macro | 0.4460 |
| f1_macro | 0.4097 |
| f1_weighted | 0.4571 |
| roc_auc_ovr_macro | 0.6548 |
| average_precision_macro | 0.4889 |

Figures: `figures/cv_macro_f1_comparison.png`, `figures/optuna_trial_history.png`, `figures/catboost_feature_importance.png`, `figures/final_test_confusion_matrix.png`, `figures/final_test_roc_ovr.png`, `figures/final_test_precision_recall.png`, plus train distribution/box/scatter plots. Final test predictions and class probabilities are in `results/final_test_predictions.csv`.

## Algorithm notes and defense

**Perceptron.** A linear classifier computes a score for each class, `s_k(x)=w_k^T x+b_k`, then predicts the highest score. The multiclass update moves weights toward the true class and away from a wrong predicted class; regularization/learning dynamics depend on `alpha`, `penalty`, `max_iter`, and `tol`. It is fast and interpretable as a linear decision boundary, but cannot represent nonlinear interactions and can be sensitive to scaling, outliers, and non-separable data. Here numeric standardization and categorical one-hot encoding are trained inside the fold pipeline.

**CatBoost / gradient boosting.** CatBoost builds an additive ensemble of decision trees, successively reducing a differentiable multiclass loss. Ordered target statistics and ordered boosting are designed to reduce target-statistic/boosting bias for categorical features. Key parameters include `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, and `random_strength`; Optuna tuned these using temporal-CV macro-F1. It can model nonlinearities and feature interactions and handles categorical features natively, but costs more compute, may overfit with excessive depth/iterations, and its importance scores are predictive attribution measures rather than causal effects. Overfitting check: selected CatBoost Mean macro-F1 was 0.4178 ± 0.0055 across folds and 0.4097 on holdout (−0.0082 absolute). This modest gap does not establish absence of overfit, but provides no large temporal collapse; holdout is later in time, so distribution shift remains relevant.

## Files and completion status

All experiment artifacts are under `outputs/person2/final/`. `logs/execution_complete.txt` confirms the runner exited successfully. Models, fold results, Optuna results, feature importance, confusion matrix, ROC and PR artifacts were generated. The student-3 handoff is a data/results reference package only; no Student 3 modeling task was performed.

# Ders notları eki — veri, grafikler ve savunma

## Veri kaynağı, kapsam ve kullanılan girdiler

Project files identify `data/matches.parquet` and `data/odds_1x2.parquet` as the feature-engineering inputs. A provider name, download URL, license or ingestion/API connection is not recorded in the inspected project documentation; external origin therefore cannot be verified.

Proje akışı şu kaynakları adlandırıyor: `step3_feature_engineering.py` dosyası `data/matches.parquet` (maç sonucu ve başlama zamanı) ile `data/odds_1x2.parquet` (oran gözlemleri) okuyor. Kişi 2 deneyleri Bet365 train/test bölümlerini ve maskelerini kullandı: `data/train_test_split/bet365_train.parquet`, `bet365_test.parquet`, `bet365_train_mask.parquet`, `bet365_test_mask.parquet`. Leakage-free CV’de ham-maskeli train ve mask kullanıldı; her fold’daki imputer yalnız fold train üzerinde fit edildi. Final holdout değerlendirmesinde ham train/test ve maskeler kullanıldı; verified Mean/KNN/Iterative dosyaları bütünlük kontrol referansı olarak incelendi, CV’ye doğrudan sokulmadı.

Kullanılan örneklem toplam 50,365 train + 12,592 test maçıdır; tarih aralığı 2018-07-05 12:45:00+00:00 – 2026-06-11 00:00:00+00:00. Hedef `target`, sınıflar Home Win 22,090, Draw 12,775, Away Win 15,500. Sınıf dağılımı dengeli değildir; çoğunluk Home Win. İlk 15 kronolojik maç için aynı `match_id` ile maskelenmiş ham ve Mean-verified değerler `lecture_materials/first_15_rows_before_after.csv` içinde. Aşağıdaki görünüm seçilen üç hareket değişkenini gösterir:

| match_id | kickoff_utc | target | home_change_pct (before → after) | draw_change_pct (before → after) | away_change_pct (before → after) |
|---:|---|---|---:|---:|---:|
| 1562402 | 2018-07-05 12:45:00+00:00 | Home Win | 6.250 → 6.250 | -4.762 → -4.762 | -4.545 → -4.545 |
| 1556324 | 2018-07-05 15:59:00+00:00 | Draw | 47.059 → 47.059 | 5.882 → 5.882 | NaN → -10.526 |
| 1556325 | 2018-07-05 16:30:00+00:00 | Home Win | -4.412 → -4.412 | 7.143 → 7.143 | NaN → 28.571 |
| 1556326 | 2018-07-05 17:00:00+00:00 | Home Win | -2.857 → -2.857 | 0.000 → 0.000 | 21.429 → 21.429 |
| 1556327 | 2018-07-05 17:00:00+00:00 | Home Win | -15.301 → -15.301 | 9.091 → 9.091 | 57.895 → 57.895 |
| 1556328 | 2018-07-05 17:30:00+00:00 | Home Win | -7.200 → -7.200 | 50.000 → 50.000 | 0.000 → 0.000 |
| 1556329 | 2018-07-05 18:00:00+00:00 | Home Win | -12.667 → -12.667 | 0.000 → 0.000 | 15.909 → 15.909 |
| 1556330 | 2018-07-05 18:45:00+00:00 | Draw | -11.765 → -11.765 | 0.000 → 0.000 | 12.500 → 12.500 |
| 1556392 | 2018-07-10 15:30:00+00:00 | Away Win | -26.667 → -26.667 | -20.000 → -20.000 | 12.782 → 12.782 |
| 1556395 | 2018-07-10 15:30:00+00:00 | Home Win | 40.000 → 40.000 | 6.250 → 6.250 | -22.222 → -22.222 |
| 1556402 | 2018-07-10 15:59:00+00:00 | Away Win | NaN → 10.000 | -17.524 → -17.524 | 2.400 → 2.400 |
| 1556396 | 2018-07-10 15:59:00+00:00 | Draw | -14.286 → -14.286 | -3.030 → -3.030 | NaN → 8.333 |
| 1559539 | 2018-07-10 15:59:00+00:00 | Away Win | 33.333 → 33.333 | 15.385 → 15.385 | -12.791 → -12.791 |
| 1556379 | 2018-07-10 18:00:00+00:00 | Away Win | 46.154 → 46.154 | 5.000 → 5.000 | -7.639 → -7.639 |
| 1556393 | 2018-07-10 18:15:00+00:00 | Home Win | -16.667 → -16.667 | 31.944 → 31.944 | 69.231 → 69.231 |


Tam 43 sütunluk veri sözlüğü `lecture_materials/data_dictionary.csv` içindedir: her sütun için kaynak dtype, anlam ve feature/hedef/kimlik/zaman/metadata rolü var. Modelden hariç tutulan zaman/kimlik ve sağlayıcı bilgileri sözlükte korunmuştur.

## İmputation öncesi ve sonrası

Karşılaştırma aynı train satırlarının `match_id` sırasını korur: önceki aşama, missingness injection sonrası train; sonraki aşama, Phase 3 mask korumalı Mean-verified train. Seçilen üç yüzde değişim sütunundaki maskeli NaN'ler dolduruldu. Doğrulanmış kurala göre gözlemlenmiş hücre değişikliği **0**; değişen değerler maskeli/impute edilebilir hücrelerdir. Sayısal özet:

| Feature | Missing before | Imputed/masked | Changed total | Changed observed | IQR flagged before | IQR flagged after |
|---|---:|---:|---:|---:|---:|---:|
| home_change_pct | 2,501 (4.97%) | 2,501 | 2,501 | 0 | 2,468 | 2,678 |
| draw_change_pct | 2,538 (5.04%) | 2,538 | 2,538 | 0 | 3,085 | 3,357 |
| away_change_pct | 2,530 (5.02%) | 2,530 | 2,530 | 0 | 2,394 | 2,593 |
| home_change | 2,448 (4.86%) | 2,448 | 2,448 | 0 | 5,879 | 6,183 |
| draw_change | 2,590 (5.14%) | 2,590 | 2,590 | 0 | 4,390 | 4,702 |
| away_change | 2,540 (5.04%) | 2,540 | 2,540 | 0 | 6,077 | 5,762 |


IQR işaretleri Tukey 1.5×IQR kuralıyla hesaplanan istatistiksel bayraklardır. Hiçbir gözlem bu nedenle silinmedi. Oran hareketlerinde uzun kuyruklar ve yüksek fakat mümkün yüzde hareketler veri hatası anlamına gelmez; mantıksal imkânsızlık/ham kayıt kanıtı olmadan bunlar korunmuştur. Boxplot görünümü okunabilirlik için her özellikte ortak 1.–99. persentil y eksenine sahiptir ve fliers çizilmemiştir; IQR bayrak sayıları tabloda ayrıca gösterilmiştir. Scatter’da ham tarafta aynı örneklenmiş satırlardan yalnız iki ekseni gözlenen eşleşmeler çizilir, sonrası Mean-imputed aynı örnek satırlarının tamamını gösterir. Scatter eksenleri paneller arasında aynıdır ve 1.–99. persentil görünüm aralığı kullanır.

Grafikler: `figures/lecture_pre_post_boxplots.png`, `figures/lecture_pre_post_scatter.png`, `figures/lecture_missingness_before_after.png`. Grafikler veri temizliği için satır silmez; yalnız görselleştirme aralığını sınırlar.

## Doğrulama, tarih ve leakage

`kickoff_utc` kronolojik artan; fold’lar expanding-window şeklinde ve train bitiş zamanı ilgili validation başlangıcından erkendir. Aynı `match_id` tekrarları data split içerisinde yoktur; train/test ID kesişimi sıfırdır. Her fold’da maçlar sadece bir validation bloğunda yer alır; önceki fold’larda eğitim için tarihsel olarak yeniden kullanılmaları expanding-window tasarımının parçasıdır.

`step3_feature_engineering.py` target’ı maç sonu skorlarından üretir ama model feature’ı olarak dışarıda bırakır. Odds kayıtlarını `prediction_time = kickoff_utc - 5 dakika` kesimine ve open/prematch fazına göre filtreler, sonra latest odds zamanının bu cutoff’u geçmediğini kontrol eder. `match_id`, `target`, `kickoff_utc`, `prediction_time`, `first_odds_time`, `last_odds_time`, `bookmaker` model feature listesinden çıkarılmıştır. Böylece hedef ve tahmin-sonrası timestamp/sonuç verisi modele girmiyor. Cross-validation’da scaler, encoder ve imputer fold train üzerinde fit edilir; validation yalnız transform edilir. Optuna validation sonuçlarını objective olarak kullanır (bu beklenen CV tuning işlemidir); final test tuning/model seçimine hiç katılmaz ve seçilen model için yalnız bir kez ölçülür. Tuning sonrası CV skoru hiperparametre seçildiği aynı fold’lardan geldiği için bir miktar iyimser olabilir; final test bu nedenle ayrıca raporlandı.

## Fold sonuçları ve baseline

Aşağıda aynı Mean fold-imputation yöntemiyle Perceptron ve CatBoost sonuçları, ayrıca her fold’un yalnız eğitim sınıf dağılımından türetilen majority-class baseline’ı verilmiştir. Accuracy ortalama ve standart sapması sample SD (`ddof=1`) ile hesaplandı.

| Fold | Validation window | Perceptron acc | Perceptron macro-F1 | CatBoost acc | CatBoost macro-F1 | Majority acc | Majority class |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 2021-11-26 20:15:00+00:00 – 2022-07-08 10:30:00+00:00 | 0.3464 | 0.3464 | 0.4948 | 0.4160 | 0.4314 | Home Win |
| 2 | 2022-07-08 23:00:00+00:00 – 2023-03-01 19:55:00+00:00 | 0.3846 | 0.3804 | 0.5119 | 0.4193 | 0.4409 | Home Win |
| 3 | 2023-03-01 20:00:00+00:00 – 2023-10-06 00:30:00+00:00 | 0.4402 | 0.3844 | 0.5138 | 0.4106 | 0.4563 | Home Win |
| 4 | 2023-10-06 16:30:00+00:00 – 2024-05-03 18:45:00+00:00 | 0.3862 | 0.3669 | 0.5187 | 0.4257 | 0.4255 | Home Win |
| 5 | 2024-05-03 19:00:00+00:00 – 2024-12-15 20:00:00+00:00 | 0.4398 | 0.3679 | 0.5273 | 0.4173 | 0.4507 | Home Win |


| Model baseline | Mean accuracy ± SD | Mean macro-F1 ± SD |
|---|---:|---:|
| perceptron | 0.3995 ± 0.0403 | 0.3692 ± 0.0149 |
| catboost | 0.5133 ± 0.0120 | 0.4178 ± 0.0055 |
| majority_train_class | 0.4410 ± 0.0128 | 0.2040 ± 0.0041 |


Tüm imputation etkileri ve standart sapmaları final rapordaki `cv_summary_mean_std.csv` içindedir; Kişi 2’nin Mean, KNN ve Iterative deneyleri aynı fold sınırlarını kullandı.

## Değişkenlerin ve algoritmaların yorumu

Perceptron her sınıf için doğrusal skor `w_k^T x + b_k` hesaplayıp en yüksek skoru seçer; yanlış sınıflandırmada gerçek sınıf ağırlığını yükseltip yanlış sınıf ağırlığını düşürür. Standardizasyon ve kategorik one-hot dönüşüm pipeline içinde fold bazında fit edilir. Model hızlı ve basit doğrusal baseline’dır; nonlinear oran etkileşimlerini tek başına temsil etmez. Başlangıç baseline’ında `max_iter=1000`, `tol=1e-3`, `alpha=0.0001`, ceza yok, sınıf ağırlığı yok kullanıldı ve `eta0` verilmediği için scikit-learn varsayılanı 1.0’dı. Ardından `eta0` için 13 değerli grid search gerçekleştirildi; sonuçlar eta0 ek bölümündedir.

CatBoost çok sınıflı log-loss’u sırayla düşüren ağaçlar topluluğu kurar. Native kategorik sütunları kullanır; gereksiz one-hot dönüşümü yoktur. Optuna `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `random_strength` aralıklarında 20 trial/yöntem, sequential CPU araması yaptı ve objective temporal CV macro-F1 idi. Gücü nonlinear ilişki ve etkileşimleri yakalamak; temel riskleri hesaplama maliyeti ve fazla derin/uzun ağaçlarda overfit. Feature importance katkı ölçüsüdür, nedensel etki değildir.

## Çalıştırma ve üretilen dosyalar

Python 3.12 ortamını etkinleştirdikten sonra proje kökünde: `python outputs/person2/final/src/run_experiments.py`. Paket pinleri `outputs/person2/phase5/requirements-person2.txt` içindedir. Deney logları `outputs/person2/final/logs/`, fold-level imputasyon cache'i `outputs/person2/final/cache/`, tablolar `outputs/person2/final/results/`, grafikler `outputs/person2/final/figures/` altındadır. Kaynak kod ve eğitim çıktıları korunmuştur; Kişi 1’in temizlik aşaması tekrarlanmadı ve Kişi 3 modeli eklenmedi.

## Perceptron eta0 tuning — supplementary results

The baseline omitted eta0, so scikit-learn used its default of 1.0. The follow-up search tested 13 logarithmically spaced values from 0.000001 to 1.0. Eta0 was selected separately for Mean, KNN and Iterative imputation by mean macro-F1 over the same five expanding-window temporal folds. Scaling/encoding remained inside the fold-fitted Pipeline. Existing fold imputation caches were checked against raw target rows, feature order, row counts and missing values; those imputers were fit only on each fold training rows. The final test was not used or re-evaluated.

| Imputation | Best eta0* | Tuned accuracy ± SD | Default accuracy | Δ accuracy | Tuned macro-F1 ± SD | Default macro-F1 | Δ macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 0.00316228 | 0.4177 ± 0.0338 | 0.3995 | +0.0183 | 0.4064 ± 0.0235 | 0.3692 | +0.0373 |
| Knn | 0.00316228 | 0.3921 ± 0.0265 | 0.4098 | -0.0176 | 0.3870 ± 0.0284 | 0.3622 | +0.0248 |
| Iterative | 0.00316228 | 0.3992 ± 0.0210 | 0.4381 | -0.0389 | 0.3817 ± 0.0080 | 0.3808 | +0.0010 |

*For KNN and Iterative, eta0 values from 0.000001 through 0.003162 produced exactly equal fold metrics. The reported value is the largest eta0 on that plateau, so it is not a uniquely identified optimum.

Macro-F1 improved by 0.0373 (Mean), 0.0248 (KNN), and 0.0010 (Iterative) over default eta0=1. Accuracy decreased by 0.0176 (KNN) and 0.0389 (Iterative), since macro-F1 was the tuning objective.

The same five folds select eta0 and provide the reported tuning score, so the score may be mildly optimistic. No final-test performance is claimed. Full candidate/fold metrics, code, and plots are in `outputs/person2/eta0_tuning/`; see `perceptron_eta0_tuning_report.md`. The original final report is unchanged.
