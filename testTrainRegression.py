from main import trainRegressor,initData
import numpy as np

x_train_stand,y0_train_stand,y1_train,x_test_stand,y0_test_stand,y1_test = initData(800)



w,b = trainRegressor(x_train_stand,y0_train_stand)

y_pred = (x_test_stand @ w) + b

RegressorAccuracy = 1 - (np.sum(abs(y0_test_stand - y_pred)) / np.sum(abs(y0_test_stand)))
print('WAPE accuracy:',RegressorAccuracy)
R2 = 1 - (np.sum((y0_test_stand - y_pred) ** 2) / np.sum((y0_test_stand - np.mean(y0_test_stand)) ** 2))
print('R2 accuracy:', R2)