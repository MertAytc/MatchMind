from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/person2/final'; MAT=OUT/'lecture_materials'; RES=OUT/'results'; FIG=OUT/'figures'; REP=OUT/'reports/student2_final_report.md'
MAT.mkdir(parents=True,exist_ok=True)
raw=pd.read_parquet(ROOT/'data/train_test_split/bet365_train.parquet')
mask=pd.read_parquet(ROOT/'data/train_test_split/bet365_train_mask.parquet').astype(bool)
after=pd.read_parquet(ROOT/'data/imputation_final_verified/bet365/mean_train_verified.parquet')
assert raw.match_id.equals(after.match_id) and raw.target.equals(after.target)
feature_cols=[c for c in raw.columns if c not in {'bookmaker','match_id','first_odds_time','last_odds_time','kickoff_utc','prediction_time','target'}]
numeric=[c for c in feature_cols if pd.api.types.is_numeric_dtype(raw[c])]
categorical=[c for c in feature_cols if c not in numeric]
assert len(feature_cols)==36

outcomes={'home':'ev sahibi galibiyeti','draw':'beraberlik','away':'deplasman galibiyeti'}
descr={}
for c in raw.columns:
    if c=='bookmaker': descr[c]='Oran sağlayıcısı; bu deneyde yalnız Bet365 alt kümesi seçildi, modele verilmedi.'
    elif c=='match_id': descr[c]='Maç için benzersiz kaynak kimliği; model özelliği değil.'
    elif c=='kickoff_utc': descr[c]='Başlama zamanı (UTC); kronolojik ayırma/CV için kullanıldı, feature değil.'
    elif c=='prediction_time': descr[c]='Tahmin kesim zamanı (başlama saatinden 5 dakika önce); modele verilmedi.'
    elif c in {'first_odds_time','last_odds_time'}: descr[c]='Kullanılabilir pre-match oran gözlemlerinin ilk/son zaman damgası; provenance kontrolünde, modele verilmedi.'
    elif c=='target': descr[c]='Maç sonucu sınıfı: Home Win, Draw veya Away Win; hedef.'
    elif c=='odds_record_count': descr[c]='Tahmin kesim zamanına kadar kullanılabilir oran gözlemi sayısı.'
    elif c.endswith('_last'): descr[c]=f"{outcomes[c.split('_')[0]]} için tahmin anına kadar gözlenen son oran."
    elif c.endswith('_mean'): descr[c]=f"{outcomes[c.split('_')[0]]} oranlarının pre-match ortalaması."
    elif c.endswith('_std'): descr[c]=f"{outcomes[c.split('_')[0]]} oranlarının pre-match standart sapması."
    elif c.endswith('_min'): descr[c]=f"{outcomes[c.split('_')[0]]} oranlarının pre-match minimumu."
    elif c.endswith('_max'): descr[c]=f"{outcomes[c.split('_')[0]]} oranlarının pre-match maksimumu."
    elif c.endswith('_open'): descr[c]=f"{outcomes[c.split('_')[0]]} için ilk/open oran gözlemi."
    elif c.endswith('_change_pct'): descr[c]=f"{outcomes[c.split('_')[0]]} son oran ile açılış oranı arasındaki yüzde değişim: 100×(last−open)/open."
    elif c.endswith('_change'): descr[c]=f"{outcomes[c.split('_')[0]]} son oran eksi açılış oranı."
    elif c=='opening_favorite': descr[c]='Açılış oranı en düşük olan sonuç kategorisi.'
    elif c=='last_favorite': descr[c]='Tahmin öncesindeki son oranı en düşük olan sonuç kategorisi.'
    elif c=='favorite_changed': descr[c]='Açılış favorisi ile son gözlem favorisi farklı mı?'
    elif c.endswith('_movement_direction'): descr[c]='Yüzde oran değişiminin yön kategorisi: >1 Increased, <−1 Decreased, aksi Stable.'
    elif c.endswith('_odds_band'): descr[c]='Oranın kategorik aralığı: Very_Low, Low, Medium, High, Very_High, Extreme.'
    else: descr[c]='Kaynak adından tek başına anlamı kesinleştirilemedi; kod/metadata ile ek doğrulama gerekir.'
dictrows=[]
for c in raw.columns:
    role='hedef' if c=='target' else 'kimlik' if c=='match_id' else 'zaman' if c in {'kickoff_utc','prediction_time','first_odds_time','last_odds_time'} else 'metadata' if c=='bookmaker' else 'özellik'
    dictrows.append({'column':c,'dtype':str(raw[c].dtype),'role':role,'model_feature':c in feature_cols,'meaning':descr[c]})
dictionary=pd.DataFrame(dictrows); dictionary.to_csv(MAT/'data_dictionary.csv',index=False,encoding='utf-8-sig')

# Fifteen chronological rows before and after imputation, same match IDs.
cols=['match_id','kickoff_utc','target','home_open','draw_open','away_open','home_change','draw_change','away_change','home_change_pct','draw_change_pct','away_change_pct']
pre=raw[cols].head(15).copy(); post=after[cols].head(15).copy()
pre.insert(2,'stage','masked_before_imputation'); post.insert(2,'stage','mean_verified_after_imputation')
pd.concat([pre,post],ignore_index=True).to_csv(MAT/'first_15_rows_before_after.csv',index=False,encoding='utf-8-sig')

selected=['home_change_pct','draw_change_pct','away_change_pct','home_change','draw_change','away_change']
stats=[]; change_records=[]
for c in selected:
    m=mask[c].to_numpy(bool); old=raw[c].to_numpy(); new=after[c].to_numpy()
    same=(pd.isna(old)&pd.isna(new))|((old==new)&~pd.isna(old))
    changed=~same
    stats.append({'column':c,'train_rows':len(raw),'missing_before':int(raw[c].isna().sum()),'missing_rate_before':raw[c].isna().mean(),'missing_after':int(after[c].isna().sum()),'mask_true':int(m.sum()),'changed_total':int(changed.sum()),'changed_masked':int((changed&m).sum()),'changed_unmasked':int((changed&~m).sum()),'raw_q1':raw[c].quantile(.25),'raw_q3':raw[c].quantile(.75),'raw_iqr_outliers':int(((raw[c]<raw[c].quantile(.25)-1.5*(raw[c].quantile(.75)-raw[c].quantile(.25)))|(raw[c]>raw[c].quantile(.75)+1.5*(raw[c].quantile(.75)-raw[c].quantile(.25)))).sum()),'verified_iqr_outliers':int(((after[c]<after[c].quantile(.25)-1.5*(after[c].quantile(.75)-after[c].quantile(.25)))|(after[c]>after[c].quantile(.75)+1.5*(after[c].quantile(.75)-after[c].quantile(.25)))).sum())})
    for i in np.flatnonzero(changed)[:15]:
        change_records.append({'match_id':raw.iloc[i].match_id,'column':c,'old_value':old[i] if not pd.isna(old[i]) else None,'new_value':new[i] if not pd.isna(new[i]) else None,'was_imputed':bool(m[i]),'imputation_method':'mean','dataset_type':'train','pipeline_stage':'masked_raw_to_verified'})
change_summary=pd.DataFrame(stats); change_summary.to_csv(MAT/'pre_post_feature_summary.csv',index=False)
pd.DataFrame(change_records).to_csv(MAT/'sample_changed_cells.csv',index=False,encoding='utf-8-sig')
assert (change_summary.changed_unmasked==0).all(), 'Observed source values changed in the verified mean dataset'

# Matched before/after boxplots: each feature has shared limits within pair. IQR flags are reported separately, never removed.
fig,axes=plt.subplots(len(selected),2,figsize=(11,10))
for i,c in enumerate(selected):
    vals=pd.concat([raw[c].rename('Before'),after[c].rename('After')],axis=1)
    qlo,qhi=np.nanquantile(np.r_[raw[c].dropna().to_numpy(),after[c].dropna().to_numpy()],[.01,.99])
    for j,name in enumerate(['Before','After']):
        sns.boxplot(y=vals[name],showfliers=False,color=('#9aa5b1' if j==0 else '#2878b5'),width=.42,ax=axes[i,j])
        axes[i,j].set_ylim(qlo,qhi); axes[i,j].set_ylabel(c); axes[i,j].set_xlabel(''); axes[i,j].set_title(f'{name} imputation' if i==0 else '')
fig.suptitle('Selected odds-change features: masked raw vs Mean imputed train (shared limits per row; 1st–99th percentile view)',y=1.01)
fig.tight_layout(); fig.savefig(FIG/'lecture_pre_post_boxplots.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Scatter using same match sample and axis bounds; before only complete observations, after contains imputed values.
xy=['home_change_pct','draw_change_pct']; n=min(6000,len(raw)); idx=np.linspace(0,len(raw)-1,n,dtype=int)
before=raw.iloc[idx][['match_id']+xy].set_index('match_id'); afterxy=after.iloc[idx][['match_id']+xy].set_index('match_id')
valid=before.dropna().index.intersection(afterxy.index)
combined=np.r_[before.loc[valid].to_numpy(),afterxy.loc[before.index].dropna().to_numpy()]
lo,hi=np.nanquantile(combined,[.01,.99])
fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
axes[0].scatter(before[xy[0]],before[xy[1]],s=8,alpha=.2,color='#6b7280'); axes[0].set_title(f'Before imputation (complete pairs n={before.dropna().shape[0]:,})')
axes[1].scatter(afterxy[xy[0]],afterxy[xy[1]],s=8,alpha=.2,color='#2878b5'); axes[1].set_title(f'After Mean imputation (same sampled rows n={len(afterxy):,})')
for ax in axes: ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_xlabel('home_change_pct')
axes[0].set_ylabel('draw_change_pct'); fig.suptitle('Matched train rows: home vs draw percentage movement (axes show 1st–99th percentile range)'); fig.tight_layout(); fig.savefig(FIG/'lecture_pre_post_scatter.png',dpi=180); plt.close(fig)

# Missingness bar plot, all model features
miss=pd.DataFrame({'column':feature_cols,'before_rate':[raw[c].isna().mean() for c in feature_cols],'after_rate':[after[c].isna().mean() for c in feature_cols]})
miss.to_csv(MAT/'feature_missingness_before_after.csv',index=False)
fig,ax=plt.subplots(figsize=(12,5)); x=np.arange(len(miss)); ax.bar(x-.2,miss.before_rate*100,width=.4,label='Before'); ax.bar(x+.2,miss.after_rate*100,width=.4,label='After'); ax.set_xticks(x); ax.set_xticklabels(miss.column,rotation=80,ha='right'); ax.set_ylabel('Missing cells (%)'); ax.set_title('Model feature missingness before and after verified Mean imputation'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'lecture_missingness_before_after.png',dpi=180); plt.close(fig)

# Majority-class baseline and same-fold (selected Mean method) model metrics.
membership=pd.read_csv(RES/'fold_membership.csv'); source=raw[['match_id','target']].set_index('match_id'); rows=[]
for fold in range(1,6):
    part=membership[membership.fold==fold]
    trids=part.loc[part.role=='train','match_id']; validids=part.loc[part.role=='validation','match_id']
    ytr=source.loc[trids,'target']; yv=source.loc[validids,'target']; majority=ytr.value_counts().index[0]
    rows.append({'fold':fold,'model':'majority_train_class','method':'none','accuracy':accuracy_score(yv,np.repeat(majority,len(yv))),'macro_f1':f1_score(yv,np.repeat(majority,len(yv)),labels=['Away Win','Draw','Home Win'],average='macro',zero_division=0),'majority_class':majority})
    cv=pd.read_csv(RES/'cv_fold_results.csv')
    for model in ['perceptron','catboost']:
        sub=cv[(cv.model==model)&(cv.method=='mean')&(cv.fold==fold)]
        rows.append({'fold':fold,'model':model,'method':'mean','accuracy':float(sub.loc[sub.metric=='accuracy','value'].iloc[0]),'macro_f1':float(sub.loc[sub.metric=='f1_macro','value'].iloc[0]),'majority_class':None})
foldtab=pd.DataFrame(rows); foldtab.to_csv(MAT/'fold_model_comparison.csv',index=False)
summary=foldtab.groupby('model')[['accuracy','macro_f1']].agg(['mean','std']).round(6); summary.to_csv(MAT/'fold_model_summary.csv')

# Report supplements with provenance limitations, sample reference, fold results, outlier interpretation.
train_class=raw.target.value_counts().reindex(['Home Win','Draw','Away Win'],fill_value=0)
origin='Project files identify `data/matches.parquet` and `data/odds_1x2.parquet` as the feature-engineering inputs. A provider name, download URL, license or ingestion/API connection is not recorded in the inspected project documentation; external origin therefore cannot be verified.'
sample_md='| match_id | kickoff_utc | target | home_change_pct (before → after) | draw_change_pct (before → after) | away_change_pct (before → after) |\n|---:|---|---|---:|---:|---:|\n'
for i in range(15):
    vals=[]
    for c in selected[:3]:
        a=raw.iloc[i][c]; b=after.iloc[i][c]
        vals.append(f'{a:.3f} → {b:.3f}' if pd.notna(a) and pd.notna(b) else f'{"NaN" if pd.isna(a) else f"{a:.3f}"} → {"NaN" if pd.isna(b) else f"{b:.3f}"}')
    sample_md+=f"| {raw.iloc[i].match_id} | {raw.iloc[i].kickoff_utc} | {raw.iloc[i].target} | {vals[0]} | {vals[1]} | {vals[2]} |\n"
fold_md='| Fold | Validation window | Perceptron acc | Perceptron macro-F1 | CatBoost acc | CatBoost macro-F1 | Majority acc | Majority class |\n|---:|---|---:|---:|---:|---:|---:|---|\n'
fold_dates=pd.read_csv(RES/'fold_date_ranges.csv')
for fold in range(1,6):
    rec=foldtab[foldtab.fold==fold].set_index('model'); d=fold_dates[fold_dates.fold==fold].iloc[0]
    fold_md+=f"| {fold} | {d.valid_start} – {d.valid_end} | {rec.loc['perceptron','accuracy']:.4f} | {rec.loc['perceptron','macro_f1']:.4f} | {rec.loc['catboost','accuracy']:.4f} | {rec.loc['catboost','macro_f1']:.4f} | {rec.loc['majority_train_class','accuracy']:.4f} | {rec.loc['majority_train_class','majority_class']} |\n"
compare_md='| Model baseline | Mean accuracy ± SD | Mean macro-F1 ± SD |\n|---|---:|---:|\n'
for name in ['perceptron','catboost','majority_train_class']:
    s=summary.loc[name]; compare_md+=f"| {name} | {s[('accuracy','mean')]:.4f} ± {s[('accuracy','std')]:.4f} | {s[('macro_f1','mean')]:.4f} ± {s[('macro_f1','std')]:.4f} |\n"
change_md='| Feature | Missing before | Imputed/masked | Changed total | Changed observed | IQR flagged before | IQR flagged after |\n|---|---:|---:|---:|---:|---:|---:|\n'
for r in change_summary.itertuples(): change_md+=f'| {r.column} | {r.missing_before:,} ({r.missing_rate_before:.2%}) | {r.mask_true:,} | {r.changed_total:,} | {r.changed_unmasked:,} | {r.raw_iqr_outliers:,} | {r.verified_iqr_outliers:,} |\n'
supp=f'''\n\n# Ders notları eki — veri, grafikler ve savunma\n\n## Veri kaynağı, kapsam ve kullanılan girdiler\n\n{origin}\n\nProje akışı şu kaynakları adlandırıyor: `step3_feature_engineering.py` dosyası `data/matches.parquet` (maç sonucu ve başlama zamanı) ile `data/odds_1x2.parquet` (oran gözlemleri) okuyor. Kişi 2 deneyleri Bet365 train/test bölümlerini ve maskelerini kullandı: `data/train_test_split/bet365_train.parquet`, `bet365_test.parquet`, `bet365_train_mask.parquet`, `bet365_test_mask.parquet`. Leakage-free CV’de ham-maskeli train ve mask kullanıldı; her fold’daki imputer yalnız fold train üzerinde fit edildi. Final holdout değerlendirmesinde ham train/test ve maskeler kullanıldı; verified Mean/KNN/Iterative dosyaları bütünlük kontrol referansı olarak incelendi, CV’ye doğrudan sokulmadı.\n\nKullanılan örneklem toplam {len(raw):,} train + {len(pd.read_parquet(ROOT/'data/train_test_split/bet365_test.parquet')):,} test maçıdır; tarih aralığı {raw.kickoff_utc.min()} – {pd.read_parquet(ROOT/'data/train_test_split/bet365_test.parquet',columns=['kickoff_utc']).kickoff_utc.max()}. Hedef `target`, sınıflar Home Win {train_class['Home Win']:,}, Draw {train_class['Draw']:,}, Away Win {train_class['Away Win']:,}. Sınıf dağılımı dengeli değildir; çoğunluk Home Win. İlk 15 kronolojik maç için aynı `match_id` ile maskelenmiş ham ve Mean-verified değerler `lecture_materials/first_15_rows_before_after.csv` içinde. Aşağıdaki görünüm seçilen üç hareket değişkenini gösterir:\n\n{sample_md}\n\nTam 43 sütunluk veri sözlüğü `lecture_materials/data_dictionary.csv` içindedir: her sütun için kaynak dtype, anlam ve feature/hedef/kimlik/zaman/metadata rolü var. Modelden hariç tutulan zaman/kimlik ve sağlayıcı bilgileri sözlükte korunmuştur.\n\n## İmputation öncesi ve sonrası\n\nKarşılaştırma aynı train satırlarının `match_id` sırasını korur: önceki aşama, missingness injection sonrası train; sonraki aşama, Phase 3 mask korumalı Mean-verified train. Seçilen üç yüzde değişim sütunundaki maskeli NaN'ler dolduruldu. Doğrulanmış kurala göre gözlemlenmiş hücre değişikliği **0**; değişen değerler maskeli/impute edilebilir hücrelerdir. Sayısal özet:\n\n{change_md}\n\nIQR işaretleri Tukey 1.5×IQR kuralıyla hesaplanan istatistiksel bayraklardır. Hiçbir gözlem bu nedenle silinmedi. Oran hareketlerinde uzun kuyruklar ve yüksek fakat mümkün yüzde hareketler veri hatası anlamına gelmez; mantıksal imkânsızlık/ham kayıt kanıtı olmadan bunlar korunmuştur. Boxplot görünümü okunabilirlik için her özellikte ortak 1.–99. persentil y eksenine sahiptir ve fliers çizilmemiştir; IQR bayrak sayıları tabloda ayrıca gösterilmiştir. Scatter’da ham tarafta aynı örneklenmiş satırlardan yalnız iki ekseni gözlenen eşleşmeler çizilir, sonrası Mean-imputed aynı örnek satırlarının tamamını gösterir. Scatter eksenleri paneller arasında aynıdır ve 1.–99. persentil görünüm aralığı kullanır.\n\nGrafikler: `figures/lecture_pre_post_boxplots.png`, `figures/lecture_pre_post_scatter.png`, `figures/lecture_missingness_before_after.png`. Grafikler veri temizliği için satır silmez; yalnız görselleştirme aralığını sınırlar.\n\n## Doğrulama, tarih ve leakage\n\n`kickoff_utc` kronolojik artan; fold’lar expanding-window şeklinde ve train bitiş zamanı ilgili validation başlangıcından erkendir. Aynı `match_id` tekrarları data split içerisinde yoktur; train/test ID kesişimi sıfırdır. Her fold’da maçlar sadece bir validation bloğunda yer alır; önceki fold’larda eğitim için tarihsel olarak yeniden kullanılmaları expanding-window tasarımının parçasıdır.\n\n`step3_feature_engineering.py` target’ı maç sonu skorlarından üretir ama model feature’ı olarak dışarıda bırakır. Odds kayıtlarını `prediction_time = kickoff_utc - 5 dakika` kesimine ve open/prematch fazına göre filtreler, sonra latest odds zamanının bu cutoff’u geçmediğini kontrol eder. `match_id`, `target`, `kickoff_utc`, `prediction_time`, `first_odds_time`, `last_odds_time`, `bookmaker` model feature listesinden çıkarılmıştır. Böylece hedef ve tahmin-sonrası timestamp/sonuç verisi modele girmiyor. Cross-validation’da scaler, encoder ve imputer fold train üzerinde fit edilir; validation yalnız transform edilir. Optuna validation sonuçlarını objective olarak kullanır (bu beklenen CV tuning işlemidir); final test tuning/model seçimine hiç katılmaz ve seçilen model için yalnız bir kez ölçülür. Tuning sonrası CV skoru hiperparametre seçildiği aynı fold’lardan geldiği için bir miktar iyimser olabilir; final test bu nedenle ayrıca raporlandı.\n\n## Fold sonuçları ve baseline\n\nAşağıda aynı Mean fold-imputation yöntemiyle Perceptron ve CatBoost sonuçları, ayrıca her fold’un yalnız eğitim sınıf dağılımından türetilen majority-class baseline’ı verilmiştir. Accuracy ortalama ve standart sapması sample SD (`ddof=1`) ile hesaplandı.\n\n{fold_md}\n\n{compare_md}\n\nTüm imputation etkileri ve standart sapmaları final rapordaki `cv_summary_mean_std.csv` içindedir; Kişi 2’nin Mean, KNN ve Iterative deneyleri aynı fold sınırlarını kullandı.\n\n## Değişkenlerin ve algoritmaların yorumu\n\nPerceptron her sınıf için doğrusal skor `w_k^T x + b_k` hesaplayıp en yüksek skoru seçer; yanlış sınıflandırmada gerçek sınıf ağırlığını yükseltip yanlış sınıf ağırlığını düşürür. Standardizasyon ve kategorik one-hot dönüşüm pipeline içinde fold bazında fit edilir. Model hızlı ve basit doğrusal baseline’dır; nonlinear oran etkileşimlerini tek başına temsil etmez. Bu deneyde `max_iter=1000`, `tol=1e-3`, `alpha=0.0001`, ceza yok, sınıf ağırlığı yok kullanıldı; ayrı Perceptron Optuna taraması yapılmadı.\n\nCatBoost çok sınıflı log-loss’u sırayla düşüren ağaçlar topluluğu kurar. Native kategorik sütunları kullanır; gereksiz one-hot dönüşümü yoktur. Optuna `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `random_strength` aralıklarında 20 trial/yöntem, sequential CPU araması yaptı ve objective temporal CV macro-F1 idi. Gücü nonlinear ilişki ve etkileşimleri yakalamak; temel riskleri hesaplama maliyeti ve fazla derin/uzun ağaçlarda overfit. Feature importance katkı ölçüsüdür, nedensel etki değildir.\n\n## Çalıştırma ve üretilen dosyalar\n\nPython 3.12 ortamını etkinleştirdikten sonra proje kökünde: `python outputs/person2/final/src/run_experiments.py`. Paket pinleri `outputs/person2/phase5/requirements-person2.txt` içindedir. Deney logları `outputs/person2/final/logs/`, fold-level imputasyon cache'i `outputs/person2/final/cache/`, tablolar `outputs/person2/final/results/`, grafikler `outputs/person2/final/figures/` altındadır. Kaynak kod ve eğitim çıktıları korunmuştur; Kişi 1’in temizlik aşaması tekrarlanmadı ve Kişi 3 modeli eklenmedi.\n'''
existing_report=REP.read_text(encoding='utf-8')
marker='# Ders notları eki — veri, grafikler ve savunma'
if marker in existing_report:
    REP.write_text(existing_report[:existing_report.index(marker)].rstrip()+supp,encoding='utf-8')
else:
    with REP.open('a',encoding='utf-8') as f: f.write(supp)
print(json.dumps({'data_dictionary_rows':len(dictionary),'sample_rows_each_stage':15,'change_summary':stats,'fold_table':foldtab.to_dict(orient='records'),'report_appended':str(REP),'figures':['lecture_pre_post_boxplots.png','lecture_pre_post_scatter.png','lecture_missingness_before_after.png']},default=str,indent=2))
