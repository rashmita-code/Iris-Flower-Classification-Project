#!/usr/bin/env python
# coding: utf-8

# # K-Nearest Neighbors (KNN) Classifier - Iris Dataset
# 
# ## Objective:
# - Train a KNN model on a labeled dataset
# - Evaluate using accuracy, confusion matrix, precision & recall
# - Compare different values of K
# 
# ## Tools Used:
# - Python
# - Pandas
# - Scikit-learn
# - Matplotlib & Seaborn

# ### Import Libraries

# In[22]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ### Load Dataset

# In[23]:


df = pd.read_csv("iris.csv")

df.head()


# ### Dataset Info

# In[24]:


df.info()


# In[25]:


df.describe()


# ### Check Missing Values

# In[26]:


df.isnull().sum()


# ### Data Visualization (Unique Touch)

# In[27]:


sns.pairplot(df, hue='species')
plt.show()


# ### Features & Target

# In[28]:


X = df.drop("species", axis=1)
y = df["species"]


# ### Train-Test Split

# In[29]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ### Feature Scaling (IMPORTANT for KNN)

# In[30]:


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ### Train KNN Model (K=3)

# In[31]:


knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)


# ### Predictions

# In[32]:


y_pred = knn.predict(X_test)


# ### Accuracy

# In[33]:


accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)


# ### Confusion Matrix

# In[34]:


cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


# ### Classification Report

# In[35]:


print(classification_report(y_test, y_pred))


# ### Compare Different K Values (IMPORTANT)

# In[36]:


k_values = range(1, 11)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    accuracies.append(acc)

print(accuracies)


# ### Plot K vs Accuracy (Makes project UNIQUE)

# In[37]:


plt.plot(k_values, accuracies, marker='o')
plt.title("K Value vs Accuracy")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.grid()
plt.show()


# ### Best K Value

# In[38]:


best_k = k_values[np.argmax(accuracies)]
print("Best K value:", best_k)


# 
# # Final Conclusion
# 
# ## Summary
# In this project, we successfully built a machine learning model to classify iris flower species based on their physical characteristics. The workflow included data preprocessing, visualization, model training, and evaluation.
# 
# ---
# 
# ## Key Findings
# - Petal length and petal width are the most influential features  
# - The dataset is well-structured and linearly separable  
# - Classification models achieve high accuracy  
# 

# In[ ]:




