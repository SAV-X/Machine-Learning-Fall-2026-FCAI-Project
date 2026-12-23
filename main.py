from LRMultivariable import GD_OptimizerMulti
from WKnn import WeightedKNN
from visualize import *
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from csv import reader
from stage1_preprocessing import run_stage1
from stage2_analysis_preparation import scale_data


def main():
    trainSamples = 800
    x_train_stand,y0_train_stand,y1_train,x_test_stand,y0_test_stand,y1_test = initData(trainSamples)
    
    # x_point = x_test_stand[100]  # Class -1
    x_point = x_test_stand[200]  # Class 1
    firePred = trainClassifier(x_train_stand,y1_train,x_point)

    if firePred == 1:
        w,b = trainRegressor(x_train_stand,y0_train_stand)
        print(f'There are high possibility of occuring fire giving this data !')
        fwiPred = (x_point @ w) + b
        print(f'The danger risk FWI is: {fwiPred}')
        return 0
    
    else:
        print(f'Class is: {firePred}')
        print('Fire occuring possibility is low -_-')
        return -1

    
def trainClassifier(x_train,y_train,x_point):
    k = 3
    firePred, distances, weights, sortLabels, = WeightedKNN(x_train, y_train, x_point, k)
    duration = 0.001
    sampling = 10
    visualizeWKNN(distances,weights,sortLabels,k,duration,sampling)

    return firePred

def trainRegressor(x_train,y_train):    
   
    #Initialize parameters
    epochs = 6000
    eta = 0.01
    sampling = 50
    duration = 0.09
    optimizer = GD_OptimizerMulti(x_train,y_train,epochs,eta,len(x_train[0]))

    w,b = visualizeMultivariable(y_train,epochs,sampling,duration,optimizer)

    return w,b

    

def initArtificialData(n_samples=1000, normalize=True, seed=42):
    rng = np.random.default_rng(seed)

    month = rng.integers(6, 10, n_samples).astype(float)          # 0: Month (6-9)
    temp = rng.uniform(22.0, 42.0, n_samples)                     # 1: Temperature (°C)
    rh = rng.uniform(21.0, 90.0, n_samples)                       # 2: Relative Humidity (%)
    ws = rng.uniform(6.0, 29.0, n_samples)                        # 3: Wind Speed (km/h)
    rain = np.maximum(0.0, rng.normal(0.5, 2.0, n_samples))       # 4: Rain (mm)
    ffmc = rng.uniform(28.6, 96.0, n_samples)                     # 5: FFMC
    dmc = rng.uniform(0.7, 65.9, n_samples)                       # 6: DMC
    dc = rng.uniform(7.0, 220.4, n_samples)                       # 7: DC
    isi = rng.uniform(0.0, 19.0, n_samples)                       # 8: ISI
    bui = rng.uniform(1.1, 68.0, n_samples)                       # 9: BUI
    region = rng.integers(0, 2, n_samples).astype(float)          # 10: Region (0=Bejaia, 1=Sidi-Bel Abbes)

    X = np.column_stack([
        month, temp, rh, ws, rain, ffmc, dmc, dc, isi, bui, region
    ])

    fwi = (
        0.55 * isi
        + 0.22 * bui
        + 0.15 * (temp - 22.0)
        - 0.08 * (rh - 21.0)
        - 1.8 * (rain > 0.5)
        + rng.normal(0, 1.2, n_samples)
    )
    fwi = np.clip(fwi, 0.0, 31.1)  
    classes = ((fwi + rng.normal(0, 1.5, n_samples)) > 7.5).astype(float)

    if normalize:
        X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)

    data = np.column_stack([X, fwi, classes])
    return data


def initData(trainSamples):
    '''
    Real dataset data preprocessing
    '''
    dataArray,colNames = run_stage1("dataset.csv",return_columns=True)
    #data array is the numpy array preprocessed before standardization
    '''
    columns order:['Temperature', 'Ws', 'Rain', 'RH', 'FFMC', 'DMC', 'DC', 
                    'ISI', 'BUI', 'Month_sin', 'Month_cos', 'Region_Bejaia', 
                    'Region_Blida', 'Region_Bouira', 'Region_Khenchela', 
                    'Region_Setif', 'Region_Sidi-Bel-Abass', 'Region_Tiaret', 
                    'Region_Tipaza', 'Region_Tizi-Ouzou', 'FWI', 'Classes']
    
    '''
    x = dataArray[:,:-2]
    y = dataArray[:,-2:]

    rng = np.random.default_rng(42)
    shuffle = rng.permutation(len(x))

    x = x[shuffle]
    y = y[shuffle]

    x_train = x[:trainSamples]
    stdX = x_train.std()
    meanX = x_train.mean()
    x_train_stand =( x_train - meanX ) / stdX

    
    x_test = x[trainSamples:]
    x_test_stand =( x_test - meanX ) / stdX



    y0_train = y[:trainSamples,0]   #FWI
    std0 = y0_train.std()
    mean0 = y0_train.mean()
    y0_train_stand =( y0_train - y0_train.mean() ) /y0_train.std()


    y0_test = y[trainSamples:,0]
    y0_test_stand = ( y0_test - mean0) /std0

    y1_train= y[:trainSamples,1] 
    y1_test = y[trainSamples:,1] 
    '''
    classes can't be standardize of course, FWI can be standardize because if the values
    of it are huge in the linear regression then the gradient become unstable requiring good 
    insight and experience in choosing eta, scaling it require to inverse the operation to find the real
    ,so we choose to play in eta instead.
    '''

    return x_train_stand,y0_train_stand,y1_train,x_test_stand,y0_test_stand,y1_test


if __name__ == '__main__':
    main()