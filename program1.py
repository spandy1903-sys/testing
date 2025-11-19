import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
iris = load_iris()
x= pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
acc = accuracy_score(y_test,y_pred)
print(f"accuatcy : {acc*100:.2f}%")
