import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier 
df=pd.DataFrame({"phone number":[1, 2, 3, 4, 5,6,7,8,9,0],
                 "result":["spam","spam","spam","spam","spam","notspam","notspam","notspam","notspam","spam"]})
x=df[["phone number"]]
y=df["result"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
model=DecisionTreeClassifier()
model.fit(x_train, y_train)
y_pred=model.predict([[8]])
print(y_pred)
