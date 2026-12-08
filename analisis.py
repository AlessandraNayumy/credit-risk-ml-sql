from pathlib import Path
import sys,sqlite3,numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,RocCurveDisplay
p=Path(__file__).parent; rng=np.random.default_rng(42)
if '--uci' in sys.argv:
    from ucimlrepo import fetch_ucirepo
    ds=fetch_ucirepo(id=350);X=ds.data.features.copy();X=X.drop(columns=[c for c in X if c.upper() in {'ID','SEX','EDUCATION','MARRIAGE','AGE','X2','X3','X4','X5'}]);y=ds.data.targets.iloc[:,0].astype(int);mode='UCI Taiwan 2005'
else:
    n=4000; X=pd.DataFrame({'deuda_ingreso':rng.beta(2,4,n),'mora_previa':rng.poisson(.5,n),'utilizacion':rng.uniform(0,1,n),'antiguedad':rng.integers(1,120,n)});z=-3+3*X.deuda_ingreso+.8*X.mora_previa+1.5*X.utilizacion-.008*X.antiguedad;y=rng.binomial(1,1/(1+np.exp(-z)));mode='SINTETICO'
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000));m.fit(Xtr,ytr);pr=m.predict_proba(Xte)[:,1];pred=pr>=.5
report=f'{mode}\nROC AUC: {roc_auc_score(yte,pr):.4f}\nAverage precision: {average_precision_score(yte,pr):.4f}\nBrier: {brier_score_loss(yte,pr):.4f}\nMatriz (umbral 0.5, ilustrativo): {confusion_matrix(yte,pred).tolist()}\n';(p/'metricas.txt').write_text(report);print(report)
scores=pd.DataFrame({'score':pr,'incumplimiento':np.asarray(yte),'segmento':pd.cut(pr,[-.01,.2,.4,.6,.8,1.01],labels=['0-20%','20-40%','40-60%','60-80%','80-100%']).astype(str)});scores.to_csv(p/'scores_test.csv',index=False)
with sqlite3.connect(p/'riesgo.db') as c:scores.to_sql('scores',c,if_exists='replace',index=False); print(pd.read_sql_query((p/'consultas.sql').read_text(),c))
RocCurveDisplay.from_predictions(yte,pr);plt.title(mode+' | ROC fuera de muestra');plt.tight_layout();plt.savefig(p/'roc.png',dpi=150)
