import pandas as pd
import seaborn as sns
dataset=sns.load_dataset("titanic")
dataset.to_csv("titanic.csv",index=False)
data=pd.read_csv("titanic.csv")
print(data.head())
print(data.isnull().sum())
print(data.shape)
print(data["survived"].value_counts())
data = data[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].copy()
data["age"]=data["age"].fillna(data["age"].median())
# data["deck"]=data["deck"].fillna(data["deck"].mode()[0])
data["embarked"]=data["embarked"].fillna(data["embarked"].mode()[0])
# data["embark_town"]=data["embark_town"].fillna(data["embark_town"].mode()[0])
print(data.isnull().sum())
data=pd.get_dummies(data,columns=["sex","embarked"],drop_first=True)
x=data.drop("survived",axis=1)
y=data["survived"]
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=100)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("y_pred",y_pred)
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred)
print("Accuracy",accuracy)
from sklearn.ensemble import RandomForestClassifier
forest=RandomForestClassifier(n_estimators=100)
forest.fit(x_train,y_train)
pred=forest.predict(x_test)
print("Presd_forest",pred)
accu=accuracy_score(y_test,pred)
print("forest_accu",accu)
from sklearn.model_selection import cross_val_score
print("Logistic_Regression",cross_val_score(model,x,y,cv=5).mean())
print("Random_Forest",cross_val_score(forest,x,y,cv=5).mean())