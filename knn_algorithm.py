import pandas as pd
import matplotlib.pyplot as pt
import sklearn.neighbors as knn
mydata = pd.read_csv("gym_vs_weight_loss.csv")
x = mydata[['weekly_gym_hours']]
y = mydata[['weight_loss_kg']]
pt.scatter(x,y)
pt.show()
model = knn.KNeighborsRegressor(n_neighbors=5)
model.fit(x,y)
print(model.predict([[10]]))