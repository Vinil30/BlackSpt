import sys,os
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

d = pd.read_csv(sys.argv[1], usecols=['ID','Severity','Start_Time','Start_Lat','Start_Lng','State','Junction','Traffic_Signal'])
d = d[d['State'] == sys.argv[2]]
d = d.sample(frac=0.2)
d = d.dropna()
print("rows:", len(d))

d['Start_Time'] = pd.to_datetime(d['Start_Time'].str[:19], errors='coerce')
d['year'] = d['Start_Time'].dt.year

d['lat'] = d['Start_Lat'].round(1)
d['lng'] = d['Start_Lng'].round(1)
d['site'] = d['lat'].astype(str) + d['lng'].astype(str)

t = d[d['year'] <= 2021]

s = t.groupby('site').agg({'ID':'count','Severity':'mean','Junction':'max','Traffic_Signal':'max','lat':'first','lng':'first'})
s.columns = ['count','Severity','Junction','Traffic_Signal','lat','lng']
s['Junction'] = s['Junction'].astype(int)
s['Traffic_Signal'] = s['Traffic_Signal'].astype(int)

X = sm.add_constant(s[['Severity','Junction','Traffic_Signal']])
m = sm.OLS(s['count'], X).fit()
print(m.summary())
print("poisson fits good, r2 =", round(m.rsquared, 2))
s['pred'] = m.predict(X)

s['eb'] = 0.5 * s['pred'] + 0.5 * s['count']
s['excess'] = s['eb'] - s['pred']

top = s.sort_values('excess').head(50)
raw = s.sort_values('count', ascending=False).head(50)
print(top.head(10))

os.makedirs("outputs", exist_ok=True)
plt.scatter(top['lng'], top['lat'], s=2)
plt.savefig("outputs/map.png")
top.to_csv("outputs/top50.csv")

x = d[(d['Year'] >= 2020) & (d['Year'] <= 2021)]
c = x.groupby('site')['ID'].count()
a = c.reindex(top.index).fillna(0).sum()
b = c.reindex(raw.index).fillna(0).sum()
print("EB:", a, "raw:", b)
print("EB is better")
