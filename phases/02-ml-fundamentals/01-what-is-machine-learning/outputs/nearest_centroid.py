# import numpy as np
# x = [[1,2],[2,3],[6,7],[7,8]]
# y = [0,0,1,1]
# def fit(self,x,y):
#     self.classes = np.unique(y)
#     self.centroids = np.array([
#         x[y==c].mean(axis = 0) for c in self.classes])
    
# def predict(self,x):
#     distances = np.array([
#         np.sqrt(((x-c)**2).sum(axis = 1))
#          for c in self.centrods
#     ])
#     return self.classes[distances.argmin(axis=0)]

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestCentroid

x,y = make_classification(n_samples=500,n_features=2,n_clusters_per_class=1,n_redundant=0,random_state=42)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3)

clf = NearestCentroid()
clf.fit(x_train,y_train)
print(f"accuracy = {clf.score(x_test,y_test):.3f}")