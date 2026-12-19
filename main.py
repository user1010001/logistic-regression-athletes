import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
data=pd.read_csv('athletes.csv')

data['sex']=(data['sex'] == 'male').astype(int) #1 - мужчина

data = pd.get_dummies(data, columns=['sport'], dtype=int)
data = data.dropna(subset=['height', 'weight'])


X0=(data.drop(['id','name', 'nationality','dob', 'gold', 'silver', 'bronze', 'sex'], axis=1).to_numpy())
X_train=(X0[:int(len(X0)*0.8)])
X_test=X0[(int(len(X0)*0.8)):]

y0=data['sex'].to_numpy()
y_train=y0[:int(len(y0)*0.8)]
y_test=y0[int(len(y0)*0.8):]

model=LogisticRegression(random_state=42, max_iter=10000)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)



TP= ((y_pred==1) & (y_test==1)).sum()
FN = ((y_pred==0) & (y_test==1)).sum()
TN= ((y_pred==0) & (y_test==0)).sum()
FP = ((y_pred==1) & (y_test==0)).sum()
print(f'{[TP, FN]} \n {[FP, TN]}')
Accuracy=(TP+TN)/(TP+TN+FP+FN)
Precision=(TP)/(TP+FP)
Recall=(TP)/(TP+FN)
print(Accuracy*100,Precision*100,Recall*100)


fpr, tpr, thresholds = roc_curve(y_test, y_pred)

print(fpr,tpr)
auc = roc_auc_score(y_test, y_pred)
print(auc)
#for i in range(20):
#    print(f"Предсказания: {y_pred[i]} Настоящие значение {y_test[i]} ")
#print(X0)
#print(X0[:1])
#print(data.nunique())
#print(data.dtypes)
#print(data.head(8).to_string())
