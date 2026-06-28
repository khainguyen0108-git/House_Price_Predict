import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
df=pd.read_csv('kc_house_data.csv')
#Sorting appropriate houses
df.info()
df.isnull().sum()
df=df[(df['bedrooms'] > 0) & (df['bedrooms'] < 11)]
Q1=df['price'].quantile(0.25)
Q3=df['price'].quantile(0.75)
IQR=Q3 - Q1
lower_bound=Q1 - 1.5 * IQR
upper_bound=Q3 + 1.5 * IQR
df=df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]
X=df.drop(columns=['price', 'id', 'date'])
y=df['price']
#Training and Test set
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size = 0.2, random_state = 0)
#Regressor (Linear Regression)
regressor = LinearRegression()
regressor.fit(X_train, y_train)
#Output
y_predict = regressor.predict(X_test)
print(f"Real Price: {y_test.head()}")
print(f"Predicted Price: {y_predict[:5]}")
#R-Squared Score
r2 = r2_score(y_test, y_predict)
print(f"R-Squared Score: {r2}")
