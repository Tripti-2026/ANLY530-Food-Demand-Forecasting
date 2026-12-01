"""Chronological model evaluation for the ANLY 530 food demand study.
Run from the repository root with the Genpact CSV at data/train.csv.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
def display(value):
    print(value)
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error

RANDOM_STATE = 42
DATA = next((p for p in [Path('data/train.csv'), Path('/content/train.csv'), Path('../data/train.csv')] if p.exists()), None)
assert DATA is not None, 'Upload train.csv to Colab or place it at data/train.csv'
df = pd.read_csv(DATA)
print('Dataset shape:', df.shape)


required = {'week','center_id','meal_id','checkout_price','base_price','emailer_for_promotion','homepage_featured','num_orders'}
assert required.issubset(df.columns), f'Missing columns: {required-set(df.columns)}'
assert df['week'].between(1,145).all()
print('Missing values per required column:'); display(df[list(sorted(required))].isna().sum().to_frame('missing'))
print('Duplicate week-center-meal keys:',df.duplicated(['week','center_id','meal_id']).sum())
print('Nonpositive prices:', int(((df.checkout_price<=0)|(df.base_price<=0)).sum()))
print('Orders range:',df.num_orders.min(),df.num_orders.max())
print('Promotion flags:');display(df[['emailer_for_promotion','homepage_featured']].value_counts().to_frame('rows'))
assert df.duplicated(['week','center_id','meal_id']).sum()==0
assert df[list(required)].notna().all().all()
df=df.sort_values(['week','center_id','meal_id']).reset_index(drop=True)
development=df[df.week<=116].copy(); holdout=df[df.week.between(117,145)].copy()
assert set(development.week).isdisjoint(set(holdout.week))
print('Development:',development.shape,'Holdout:',holdout.shape)

def make_features(frame):
    x=frame.copy()
    x['discount_amount']=(x.base_price-x.checkout_price).clip(lower=0)
    x['discount_pct']=x['discount_amount']/x.base_price.where(x.base_price>0, np.nan)
    x['discount_pct']=x['discount_pct'].replace([np.inf,-np.inf],np.nan).fillna(0).clip(0,1)
    x['any_promotion']=((x.emailer_for_promotion==1)|(x.homepage_featured==1)).astype(int)
    x['both_promotions']=((x.emailer_for_promotion==1)&(x.homepage_featured==1)).astype(int)
    return x
raw_features=['week','center_id','meal_id','checkout_price','base_price','emailer_for_promotion','homepage_featured']
engineered_features=raw_features+['discount_amount','discount_pct','any_promotion','both_promotions']
cat=['center_id','meal_id']

def linear_pipeline(features, model):
    num=[c for c in features if c not in cat]
    try: enc=OneHotEncoder(handle_unknown='ignore',sparse_output=True)
    except TypeError: enc=OneHotEncoder(handle_unknown='ignore',sparse=True)
    prep=ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
        ('ids',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',enc)]),cat)])
    return Pipeline([('preprocess',prep),('model',model)])

# Tree models use compact numeric features with center/meal identifiers as categories encoded via
# training-only category maps (unseen IDs become -1). Ordinal codes are an approximation, not a
# natural ordering; this limitation is considered in the report.
def tree_matrix(training, future):
    tr=make_features(training); fu=make_features(future)
    cols=[c for c in engineered_features if c not in cat]+cat
    for col in cat:
        mapping={v:i for i,v in enumerate(sorted(tr[col].dropna().unique()))}
        tr[col]=tr[col].map(mapping).fillna(-1)
        fu[col]=fu[col].map(mapping).fillna(-1)
    return tr[cols].fillna(0),fu[cols].fillna(0)

def historical_predict(history,future):
    avg=history.groupby(['center_id','meal_id']).num_orders.mean()
    keys=pd.MultiIndex.from_frame(future[['center_id','meal_id']])
    p=avg.reindex(keys).to_numpy()
    return np.where(np.isnan(p),history.num_orders.mean(),p)

MODEL_NAMES=['Historical mean','Linear (raw)','Ridge (raw)','Ridge (engineered)','Gradient boosting (engineered)']
def predict(name,tr,va):
    if name=='Historical mean': p=historical_predict(tr,va)
    elif name=='Gradient boosting (engineered)':
        xtr,xva=tree_matrix(tr,va)
        # Limited complexity for feasible Colab CPU execution; no tuning on holdout.
        m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=0.08,
                                         l2_regularization=10.0,random_state=RANDOM_STATE)
        m.fit(xtr,tr.num_orders);p=m.predict(xva)
    else:
        engineered=name=='Ridge (engineered)'
        features=engineered_features if engineered else raw_features
        trf=make_features(tr) if engineered else tr
        vaf=make_features(va) if engineered else va
        model=LinearRegression() if name=='Linear (raw)' else Ridge(alpha=10.0)
        pipe=linear_pipeline(features,model)
        pipe.fit(trf[features],tr.num_orders)
        p=pipe.predict(vaf[features])
    return np.maximum(0,np.asarray(p,dtype=float))

def metrics(y,p):
    return {'mae':mean_absolute_error(y,p),
            'rmse':np.sqrt(mean_squared_error(y,p)),
            'bias_pred_minus_actual':float(np.mean(p-np.asarray(y)))}

fold_specs=[(1,56,57,68),(1,68,69,80),(1,80,81,92),(1,92,93,104),(1,104,105,116)]
rows=[]; diagnostics={}
for fold,(a,b,c,d) in enumerate(fold_specs,1):
    tr=development[development.week.between(a,b)]
    va=development[development.week.between(c,d)]
    print(f'Fold {fold}: train {a}–{b} ({len(tr):,} rows), validate {c}–{d} ({len(va):,} rows)')
    for name in MODEL_NAMES:
        p=predict(name,tr,va)
        rows.append({'fold':fold,'train_end':b,'validation_start':c,'validation_end':d,
                     'model':name,**metrics(va.num_orders,p)})
        if fold==5 and name in ['Historical mean','Ridge (raw)']:
            diagnostics[name]=pd.DataFrame({'actual':va.num_orders.to_numpy(),
                                            'fitted':p,'residual_actual_minus_fitted':va.num_orders.to_numpy()-p})
cv=pd.DataFrame(rows)
summary=cv.groupby('model')[['mae','rmse','bias_pred_minus_actual']].agg(['mean','std'])
display(summary.round(2))

segment_rows=[]
for fold,(a,b,c,d) in enumerate(fold_specs,1):
    tr=development[development.week.between(a,b)];va=development[development.week.between(c,d)]
    q1,q2=tr.num_orders.quantile([1/3,2/3])
    segments=pd.cut(va.num_orders,[-np.inf,q1,q2,np.inf],labels=['Low','Medium','High'])
    for name in MODEL_NAMES:
        p=predict(name,tr,va)
        for segment in ['Low','Medium','High']:
            mask=(segments==segment).to_numpy()
            segment_rows.append({'fold':fold,'model':name,'segment':segment,'n':int(mask.sum()),
                                 **metrics(va.num_orders.to_numpy()[mask],p[mask])})
segment_cv=pd.DataFrame(segment_rows)
display(segment_cv.groupby(['segment','model'])[['mae','rmse','bias_pred_minus_actual']].mean().round(2))

# Extend the five sampled origins to every development week in the validation period.
# Only the historical mean and gradient boosting enter this diagnostic.
rolling_rows = []
for week in range(57, 117):
    history = development.loc[development.week < week]
    future = development.loc[development.week == week]
    for model_name in ["Historical mean", "Gradient boosting (engineered)"]:
        prediction = predict(model_name, history, future)
        result = metrics(future.num_orders, prediction)
        # MAE = under + over and signed bias = over - under.
        under = (result["mae"] - result["bias_pred_minus_actual"]) / 2
        over = (result["mae"] + result["bias_pred_minus_actual"]) / 2
        rolling_rows.append({
            "week": week, "model": model_name, **result,
            "underforecast_units": under, "overforecast_units": over,
            "loss_2_to_1": 2 * under + over,
        })
rolling = pd.DataFrame(rolling_rows)
selected = cv.groupby("model").mae.mean().idxmin()
holdout_metrics = metrics(holdout.num_orders, predict(selected, development, holdout))
out = Path("results")
out.mkdir(exist_ok=True)
cv.to_csv(out / "block_validation.csv", index=False)
segment_cv.to_csv(out / "demand_segments.csv", index=False)
rolling.to_csv(out / "rolling_validation.csv", index=False)
pd.DataFrame([{"model": selected, **holdout_metrics}]).to_csv(out / "holdout.csv", index=False)
print(rolling.groupby("model").mean(numeric_only=True).round(3))
print(selected, holdout_metrics)

labels = {"Historical mean": "Historical mean", "Gradient boosting (engineered)": "Gradient boosting"}
colors = {"Historical mean": "#24605a", "Gradient boosting (engineered)": "#b45128"}
fig, ax = plt.subplots(figsize=(8.2, 3.2))
for model_name, rows in rolling.groupby("model"):
    ax.plot(rows.week, rows.mae, label=labels[model_name], color=colors[model_name], linewidth=1.7)
ax.set(xlabel="Forecast week", ylabel="MAE (orders)")
ax.grid(axis="y", alpha=.22)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncols=2, loc="upper right")
fig.tight_layout()
fig.savefig(out / "rolling_mae.png", dpi=220)
