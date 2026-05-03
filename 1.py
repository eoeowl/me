import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

t = list(range(1, 17))
y = [5.6, 4.7, 5.2, 9.1, 7, 5.1, 6, 10.2, 8.2, 5.6, 6.4, 10.8, 9.1, 6.7, 7.5, 11.3]

df = pd.DataFrame({"t": t, "y": y})

plt.plot(df["t"], df["y"], marker='o')
plt.title("Временной ряд")
plt.xlabel("t")
plt.ylabel("y")
plt.grid()
plt.show()

plot_acf(df["y"], lags=12)
plt.show()

df["trend"] = df["y"].rolling(window=4).mean()

df["trend_centered"] = df["trend"].rolling(window=2).mean()

print(df)

df["detrended"] = df["y"] - df["trend_centered"]

df["season"] = df["t"] % 4
df.loc[df["season"] == 0, "season"] = 4

seasonal = df.groupby("season")["detrended"].mean()
print(seasonal)

last_trend = df["trend_centered"].iloc[-1]

forecast_1 = last_trend + seasonal[1]
forecast_2 = last_trend + seasonal[2]

print("Прогноз:")
print("t=17:", forecast_1)
print("t=18:", forecast_2)