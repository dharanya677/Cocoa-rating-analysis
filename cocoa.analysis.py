#=================================RATING ANALYSIS=================================
#=================================IMPORT REQUIRMENT LIBRARY=================================
import pandas as pd 

import matplotlib.pyplot as plt
#=================================LODA DATA=================================

df=pd.read_csv('coco_analysis.csv')

#=================================DISPLAYING RECORDS=================================

print(df.head())
print(df.shape)
print(df.columns)

print(df.isnull().sum())#isnull check missing or null values 
                        #sum calculat the total no of missing values in each column.

df.info()
print(df[df["Review Date"].isnull()])#display row with missing review dates

#=================================DATA CLEANING=================================

print(df[df.duplicated(keep=False)])#it ues to display all duplicte rows
print(df["Rating"].duplicated().sum())
print(df.duplicated().sum())
#=================================MANAGE MISSING VALUES=================================

df['Review Date']=df['Review Date'].fillna(df['Review Date'].mode()[0])#NUMARICAL COLOUMNS

#=================================unique,NUNIQUE,,VALUE_COUNT=================================

print(df['Cocoa Percent'].unique())#how many values
print(df['Cocoa Percent'].nunique())#to find how many different values in data
print(df['Cocoa Percent'].value_counts())#how many times th snae value repited

Rating_analysis= df.groupby("Rating")["Company"].count()#it groupby the same rating data it select the company column and count the every rating in the group
print(Rating_analysis)

print(df.groupby("Company")["Rating"].mean())# It calculate the average rating 

#=================================IMPORT LIBRARY=================================
import matplotlib.pyplot as plt

#=================================BAR CHART=================================
df["Rating"].value_counts().sort_index().plot(kind="bar",color=["brown","black"])
plt.title("COCO RATING ANALYSIS",fontsize=16,fontweight="bold")
plt.xlabel("RATING",fontweight="bold")
plt.ylabel("COMPANY")

plt.show()

#=================================PIE CHART=================================

rating_count=df["Rating"].value_counts()

plt.figure(figsize=(7,7),
        facecolor="#D8BF96")


plt.pie(rating_count,#used to create a pie chart
          labels=None,#rating names
          autopct=None,
          startangle=90)
         
plt.legend(rating_count.index,
           title="COCO RATING ANALYSIS",
           loc="center left",
           bbox_to_anchor=(1,0,0.5,1))

plt.title("COCO RATING ANALYSIS",
          color="#840303",
           fontsize=18)

plt.tight_layout()#layout adjust 

plt.show() 

#=================================LINE CHART=================================

Rating_count=df["Rating"].value_counts().sort_index()
plt.figure(figsize=(8,5))

plt.plot(
    Rating_count.index,
    Rating_count.values,
    color="brown",
    marker="o",
    linewidth=2
)
plt.title("COCO RATING ANALYSIS",
          color="brown",
          fontsize=16,
          fontweight="bold"
          )
plt.xlabel("Cocoa Rating")
plt.ylabel("Cocoa Percent")
#average rating

print("average rating:")
print(df["Rating"].mean())

#highest rating

print("Highst rating:")
print(df["Rating"].max())

#lowest rating

print("Lowest Rating:")
print(df["Rating"].min())

plt.grid(True,alpha=0.3)

plt.show()

#=================================SCATTER PLOT=================================

print(df.columns)

df["Cocoa Percent"]=pd.to_numeric(df["Cocoa Percent"].astype(str).str.replace("%","",regex=False),errors="coerce")
plt.figure(figsize=(8,5))
plt.scatter(
    df["Cocoa Percent"],
    df["Rating"],
    color="Brown",
    alpha=0.5
    )

plt.title("COCOA PRECENT VS RATING",
          fontsize=16,
          fontweight="bold")
plt.xlabel("COCOA PERCENT")
plt.ylabel("RATING")

plt.grid(True,alpha=0.3)
plt.show()
# =================================HISTOGRAM =================================
plt.figure(figsize=(10,5))

plt.hist(df["Rating"],bins=10,color="brown",edgecolor="black")
plt.title("COCO RATING DISTRIBUTION")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.show()
#=================================CORRELATION & HEATMAP =================================
#correlation
import seaborn as sns
import matplotlib.pyplot as plt

corr=df.corr(numeric_only=True)

print(corr)
#Heatmap
plt.figure(figsize=(10,6))


sns.heatmap(corr,annot=True,cmap="coolwarm")
plt.title("COCO RATING CORRELATION")
plt.show()

#================================= GROUPBY country wise rating analysis =================================

country_rating=df.groupby("Company Location")["Rating"].mean()
print(country_rating.sort_values(ascending=False).head(10))

# =================================VISUALIZATION =================================
country_rating.head(10).plot(kind="bar",figsize=(10,5),color="brown")
                             
plt.title("Top 10 countries by average rating coco rating",fontweight="bold")

plt.xlabel("Country",fontweight="bold")
plt.ylabel("Average Rating",fontweight="bold")
plt.show()
 
country_rating=country_rating.sort_values(ascending=False)#highest value to lowest value

print(country_rating.head(10))
#=================================SEABORN LINE CHART=================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
percent_rating=df.groupby("Cocoa Percent")['Rating'].mean().reset_index()
sns.lineplot(x="Cocoa Percent",y="Rating",data=percent_rating)
highest_rating=percent_rating["Rating"].max()
print("HIGHEST RATING:",highest_rating)

plt.title("Percent Rating",fontweight="bold")
plt.xlabel("Cocoa Percent",fontweight="bold")
plt.ylabel("Rating",fontweight="bold")
plt.axhline(y=highest_rating,color='red',linestyle='--',label="HIGHEST RATING")
plt.show()
#=================================REGRESSION PLOT(SEABORN)=================================
df["Cocoa_Num"]=df["Cocoa Percent"].astype(str).str.replace("%","").astype(float)
sns.regplot(data=df,x="Cocoa_Num",y="Rating",scatter_kws={"color":"brown"},line_kws={"color":"black"})

plt.title("Percent Rating",fontweight="bold")
plt.xlabel("Cocoa_Num",fontweight="bold")
plt.ylabel("Rating",fontweight="bold")
plt.show()
#=================================MEACHIN LEARNIG==================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import  LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

x = df[["Cocoa_Num"]]
y = df["Rating"]

X_train,X_test,y_train,y_test = train_test_split (x,y,test_size=0.2,random_state=42)
print("ML DATA SPLIT SUCCESSFUL")
print("X_train:",X_train.shape)
print("X_test:",X_test.shape)
print("y_train:",y_train.shape)
print("y_test:",y_test.shape)

model = LinearRegression()
model.fit(X_train,y_train)
print(f"Model coefficients: {model.coef_}")
print(f"Model intercept: {model.intercept_}")

y_pred= model.predict(X_test)#evaluated the model
print("MSE:",mean_squared_error(y_test,y_pred))
print("R2:",r2_score(y_test,y_pred))

plt.scatter(X_test,y_test,color="brown",label="Actual")
plt.plot(X_test,y_pred,color="blue",label="predicted line")
plt.title("cocoa % vs Rating")
plt.xlabel("Cocoa_Num",fontweight="bold")
plt.ylabel("Rating",fontweight="bold")
plt.legend()
plt.show()

sample= pd.DataFrame(([70]),columns=["Cocoa_Num"])
print("predicted rating for 70% cocoa:", model.predict(sample)[0])