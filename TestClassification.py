from main import initData
from WKnn import WeightedKNN
import numpy as np

x_train_stand,y0_train_stand,y1_train,x_test_stand,y0_test_stand,y1_test = initData(800)




def trainClassifier(x_train,y_train,x_point):
    k = 5
    firePred, distances, weights, sortLabels, = WeightedKNN(x_train, y_train, x_point, k)
    return firePred


error = 0
total = len(y1_test)
for i in range(total):
    pred = trainClassifier(x_train_stand,y1_train,x_test_stand[i])

    if pred != y1_test[i]:
        error += 1
print()
print()
print('WKNN accuracy:')
print(1 - error / total)
