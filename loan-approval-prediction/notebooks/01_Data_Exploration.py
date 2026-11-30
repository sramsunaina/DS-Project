import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

file_path = os.path.join("loan-approval-prediction","data", "raw", "loan_approval_dataset.csv")

data = pd.read_csv(file_path)
print("Data Loaded Successfully")

#Gives top 5 rows
print(data.head())
#gives 4 sample records
print(data.sample(4))
#Gives information about data like dtypes, columns, non-null values
print(data.info())


#gives summary statistics
print(data.describe())
print(data.isnull().sum())
print(data.isna().sum())


#removed leading and trailing whitespace
data.columns=data.columns.str.strip()
corr_matrix = data.corr(numeric_only=True)
print(corr_matrix)
print(data['loan_status'].value_counts())
print(data['loan_status'].value_counts(normalize=True))
print(data.describe(include=object))

data.loc[3812]
print(data.loc[[3813,3836]])
print(data.loc[[0,1]])

print(data.iloc[0:2,0:3]) 
print(data.iloc[::2])
print(data['loan_status'].unique()) 
data['loan_status']=data['loan_status'].str.strip()
print(data['loan_status'])
print(data.loc[(data['loan_status']=='Approved') & (data['cibil_score']<500)])


# #Building scatter plot
fig, ax = plt.subplots(figsize=(6,4))
ax = sns.scatterplot(data=data, x=data["income_annum"], y=data['bank_asset_value'])
ax.ticklabel_format(style="plain", axis="both", useOffset=False)
plt.title("Scatter plot between income annual and bank asset value")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/scatter_plot.png")
plt.show()


#Building pairplot
pair_plot=sns.pairplot(data)
pair_plot.figure.suptitle("Pair Plot")
# Loop through to remove 1e7 scientific notation
for ax in pair_plot.axes.flat:
    ax.ticklabel_format(style='plain', axis='both')
    ax.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/pairplot.png")
plt.show()

#Building Histogram
plt.hist(data['loan_status'])
plt.title("Histogram of loan status")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/histogram_loan_status.png")
plt.show()

a=data.loc[(data['cibil_score']<400)].value_counts().sum()
b=data.loc[(data['cibil_score']>400) & (data['cibil_score']<600)].value_counts().sum()
c=data.loc[(data['cibil_score']>600)].value_counts().sum()

#Piechart
z=np.array([a,b,c])
labels=["cibil_score <400","cibil_score >400 and <600","cibil_score > 600"]
plt.pie(z,labels=labels,autopct='%1.1f%%')
plt.title("Piechart for cibil scores")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/piechart.png")
plt.show()

#Building displot
sns.displot(data['loan_amount'],kind='kde')
plt.title("Displot")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/displot.png")
plt.show()

#Building histogram
sns.histplot(x=data['bank_asset_value'])
plt.title("Hist plot bank asset value")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/bank_asset_value_histogram.png")
plt.show()

#Building boxplot
ax=sns.boxplot(data['loan_amount'])
plt.title("Boxplot of loan amount")
ax.ticklabel_format(style="plain", axis="y")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/loan_amount_boxplot.png")
plt.show()

#Boxplot
ax1=sns.boxplot(data['income_annum'])
plt.title("Boxplot of annual income")
ax1.ticklabel_format(style="plain", axis="y")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/annual_income_boxplot.png")
plt.show()

#Boxplot
sns.boxplot(x=data['cibil_score'])
plt.title("Boxplot of cibil score")
plt.savefig("/Users/sunainasram/Downloads/DS-Project-1/loan-approval-prediction/reports/cibil_score_boxplot.png")
plt.show()
