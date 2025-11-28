import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn import neighbors
from sklearn import tree
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler

wine=datasets.load_wine()

X=pd.DataFrame(wine.data,columns=wine.feature_names)
y=wine.target

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

kmeans=KMeans(n_clusters=3,n_init='auto',random_state=50)
kmeans.fit(X_scaled)

#檢視分群labels
# colormap=np.array(['r','b','green'])
# plt.figure(figsize=(10,4))
# plt.subplot(1,2,1)
# plt.scatter(X['malic_acid'], X['proline'], c=colormap[kmeans.labels_])
# plt.subplot(1,2,2)
# plt.scatter(X['malic_acid'], X['proline'], c=colormap[y])
# plt.show()
# print(kmeans.labels_)
# print(y)
pred_y=np.choose(kmeans.labels_,[1,0,2])


#Accuracy Check
score=sm.accuracy_score(y, pred_y)
print('Accuracy Score by KMeans: ',score)

#Split to Test/Train sets
XTrain, XTest, YTrain, YTest=tts(X_scaled,y,test_size=0.33,random_state=50)

#Logistic Regression
lr=linear_model.LogisticRegression()
lr.fit(XTrain,YTrain)
print("Score by Logistic Regression",lr.score(XTest, YTest))

#Decision Tree
dtree=tree.DecisionTreeClassifier()
dtree.fit(XTrain,YTrain)
print("Score by Decision Tree",dtree.score(XTest, YTest))

#KNeighbors
knn=neighbors.KNeighborsClassifier(n_neighbors=5)
knn.fit(XTrain,YTrain)
print("Score by K Neighbors",knn.score(XTest, YTest))






