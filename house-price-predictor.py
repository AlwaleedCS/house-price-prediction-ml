import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('C:\VS Code\python_projects\data.csv')
df = df.drop('Address', axis=1)


X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 1)
ln = LinearRegression()

ln.fit(X_train, y_train)
y_pred = ln.predict(X_test)

print(y_pred[1:2])
print(y_test[1:2])