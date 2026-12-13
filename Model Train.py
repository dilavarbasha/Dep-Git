#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# In[4]:


df= pd.read_csv('claimants.csv')
df.shape


# In[5]:


df.head()


# In[6]:


#### info
df.info()


# In[7]:


#### Duplicates
df.duplicated().sum()


# In[8]:


#### missing values
df.isnull().sum()


# In[9]:


df.fillna({'CLMSEX':df.CLMSEX.mode()[0],'CLMINSUR':df.CLMINSUR.mode()[0],
           'SEATBELT':df.SEATBELT.mode()[0],'CLMAGE':df.CLMAGE.median()},inplace=True)


# In[10]:


df.isnull().sum()


# In[11]:


#### outlier check
df.boxplot()
plt.show()


# In[12]:


#### outlier capping
def outlier_capping(df,column):
    Q1= df[column].quantile(0.25)
    Q3= df[column].quantile(0.75)
    IQR= Q3-Q1
    lower_extreme= Q1-1.5*IQR
    upper_extreme= Q3+1.5*IQR
    df[column]= df[column].apply(lambda x: lower_extreme if x<lower_extreme else upper_extreme if x>upper_extreme else x)
for col in df.select_dtypes(include=['int','float']).columns:
    outlier_capping(df,col)


# In[13]:


df.boxplot()
plt.show()


# In[14]:


target= df[['ATTORNEY']]
features= df.drop(columns=['ATTORNEY','CASENUM'])


# In[15]:


#### Train_Test_Split
x_train,x_test,y_train,y_test= train_test_split(features,target,train_size=0.8,random_state=100,stratify=target.ATTORNEY)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)


# In[20]:


x_train.head()


# In[16]:


#### Standardization
std_sca=StandardScaler()
x_train[['CLMAGE','LOSS']]= std_sca.fit_transform(x_train[['CLMAGE','LOSS']])
x_test[['CLMAGE','LOSS']]= std_sca.transform(x_test[['CLMAGE','LOSS']])


# In[17]:


log_model=LogisticRegression()
log_model.fit(x_train,y_train)
y_pred= log_model.predict(x_test)
accuracy_score(y_test,y_pred)


# In[18]:


import pickle
file= 'log32.pkl'
file1= 'std32.pkl'


# In[19]:


pickle.dump(log_model,open(file,'wb'))
pickle.dump(std_sca,open(file1,'wb'))


# In[ ]:




