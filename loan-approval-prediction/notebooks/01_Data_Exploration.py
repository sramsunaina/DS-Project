import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


data=pd.read_csv('/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/data/raw/loan_approval_dataset.csv')
#Gives top 5 rows
print(data.head())
#gives 4 sample records
print(data.sample(4))

#Gives information about data like dtypes, columns, non-null values
print(data.info())
#gives summary statistics
print(data.describe())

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

plt.scatter(data['income_annum'],data['bank_asset_value'])
plt.title("Scatter plot between income annual and bank asset value")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/scatterplot.png")
plt.show()

sns.pairplot(data)
plt.title("PAIRPLOT")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/pairplot.png")

plt.show()

plt.hist(data['loan_status'])
plt.title("Histogram of loan status")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/histogram.png")

plt.show()

a=data.loc[(data['cibil_score']<400)].value_counts().sum()
b=data.loc[(data['cibil_score']>400) & (data['cibil_score']<600)].value_counts().sum()
c=data.loc[(data['cibil_score']>600)].value_counts().sum()


z=np.array([a,b,c])

# # # z=np.array([30,40,60])
labels=["cibil_score less than 400","cibil_score greater than 400 and less than 600","cibil_score greater than 600"]

plt.pie(z,labels=labels,autopct='%1.1f%%')
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/piechart.png")

plt.show()

filtered_data=data.loc[(data['loan_status']=='Approved') & (data['cibil_score']<500)]
plt.figure(figsize=(8, 5))
sns.barplot(
    data=data, 
    x='loan_status',        # Categorical (Yes/No)
    y='cibil_score',   # Numeric          
)

plt.title('Bar chart')
plt.xlabel('loan status')
plt.ylabel('cibil score')
plt.tight_layout()
plt.show()

sns.displot(data['loan_amount'],kind='kde')
plt.title("Displot")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/displot.png")

plt.show()


sns.histplot(x=data['bank_asset_value'])
plt.title("Hist plot bank asset value")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/histplot.png")

plt.show()

sns.boxplot(data['loan_amount'])
plt.title("Boxplot of loan amount")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/boxplot_loan_amount.png")

plt.show()

sns.boxplot(data['income_annum'])
plt.title("Boxplot of annual income")
plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/boxplot_annual_income.png")

plt.show()

sns.boxplot(x=data['cibil_score'])
plt.title("Boxplot of cibil score")

plt.savefig("/Users/sunainasram/loan-approval-prediction/DS-Project/loan-approval-prediction/reports/boxplot_cibil_score.png")

plt.show()



print(data.isnull().sum())
print(data.isna().sum())




