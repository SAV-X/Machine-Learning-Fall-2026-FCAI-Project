from main import trainClassifier,initData
import numpy as np

x_train_stand,y0_train_stand,y1_train,x_test_stand,y0_test_stand,y1_test = initData(800)



xPoint = x_test_stand[150]
realClass = y1_test[150]

pred = trainClassifier(x_train_stand,y1_train,xPoint)

print('X Point')
print(xPoint)
print()
print('Real class')
print(realClass)
print()
print('Fire prediction')
print(pred)
print()



