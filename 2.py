import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

x = np.array([1,2,3,4,5,6,7,8]).reshape(-1,1)
y = np.array([3,5,7,9,11,13,15,17])

model = LinearRegression()
model.fit(x, y)

y_pred = model.predict(x)

plt.scatter(x, y)
plt.plot(x, y_pred)
plt.title("Линейная регрессия")
plt.xlabel("x")
plt.ylabel("y")
plt.show()

print("a (наклон):", model.coef_[0])
print("b (сдвиг):", model.intercept_)