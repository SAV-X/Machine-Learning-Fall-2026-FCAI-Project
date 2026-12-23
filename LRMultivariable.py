import numpy as np
import matplotlib.pyplot as plt


def GD_OptimizerMulti(x,y,epochs,eta,features):
    np.random.seed(42)
    w = np.random.rand(features)  #initial weight we start with
    b = np.random.rand(1)[0] ##initial bias we start with

    for update in range(epochs):
        y_hats = (x @ w) + b    
        costVal = 0.5 * (np.mean((y_hats - y)**2))

        w = w - eta * (x.T @ (y_hats - y)) / len(x)
        b = b - eta * (np.mean(y_hats - y)) #mean method here because in w we have to solve things manually  

        if costVal < 1e-5:  #Tolerance error
            print(f'Update num:{update}')
            print(f'w:{w}')
            print(f'b:{b}')
            print(f'cost:{costVal}')
            print()
            yield (-1,w,b,y_hats,costVal)
            break

        print(f'Update num:{update}')
        print(f'w:{w}')
        print(f'b:{b}')
        print(f'cost:{costVal}')
        print()       
        yield (update,w,b,y_hats,costVal)

















