from sklearn import datasets
wine = datasets.load_wine()
print(wine)

from sklearn.model_selection import train_test_split

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=4)

print(X_train.shape)
print(X_test.shape)

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)
from sklearn import metrics

print("Accuracy:",metrics.accuracy_score(y_test, y_pred))

classes  = {0: 'class_0', 1: 'class_1', 2: 'class_2'}

x_new = [[14, 1.5, 2.5, 15, 120, 3.0, 3.2, 0.2, 2.0, 5.0, 1.0, 3.0, 1000],
         [11, 3.5, 2.0, 25, 80, 1.5, 1.0, 0.5, 1.0, 2.0, 0.7, 1.5, 400]]
y_predict = knn.predict(x_new)

print(classes[y_predict[0]])
print(classes[y_predict[1]])