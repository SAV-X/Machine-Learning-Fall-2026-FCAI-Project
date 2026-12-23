import matplotlib.pyplot as plt 
import numpy as np
import matplotlib.pyplot as plt



def main():
    '''
    Runs simple visualize on random data

    '''
    from LRSimple import GD_OptimizerSimple
    means = [4,10]
    cov_matrix = [[20,15],[15,20]]
    samples = 500
    data = np.random.multivariate_normal(means,
                                        cov_matrix,
                                        samples)
    x = data[:,0]
    y = data[:,1]

    eta = 0.01
    epochs = 1000
    duration = 1
    sampling = 20
    optimizer = GD_OptimizerSimple(x,y,epochs,eta)
    visualizeSimple(x,y,epochs,eta,sampling,duration,optimizer)


def visualizeSimple(x,y,epochs,eta,sampling,duration,simpleOptimizer) -> None: 

    update = 0
    plt.style.use('dark_background')
    plt.figure(figsize = (5,3),dpi = 200)
    ax1 = plt.subplot(1,3,1)
    ax2 = plt.subplot(1,3,2)
    ax3 = plt.subplot(1,3,3,projection = '3d')

    ax1.scatter(x, y, color='yellow', alpha=0.3, s=3)
    ax1.set_xlabel('featues')
    ax1.set_ylabel('labels')
    ax2.set_ylabel('cost')
    ax2.set_xlabel('updates')
    ax3.set_zlabel('cost')
    ax3.set_ylabel('Bias')
    ax3.set_xlabel('weight')


    update = 0
    for i,w,b, y_hat, cost in simpleOptimizer:
        if (i == epochs - 1) or (i == -1): #The last update plot
            ax1.plot(x, y_hat, label='Fitted line', alpha=0.9, color='green')
            ax2.plot(update, cost, 'r.', alpha=0.8)
            ax3.plot(w, b, cost, 'r.', color='red')
            plt.pause(duration)

        else:
            if update % sampling == 0:  # Plot every sample 
                ax1.plot(x, y_hat, alpha=0.3, color='grey')
                plt.pause(duration)

            
                ax2.plot(update, cost, 'b.', alpha=0.5)
                plt.pause(duration)

                ax3.plot(w, b, cost, 'b.', color='yellow')
                plt.pause(duration)

            update += 1

    ax1.legend()
    plt.show()





def visualizeMultivariable(y,epochs,sampling,duration,multiOptimizer):
    '''
    Visualize more than 1 feature data 
    '''

    plt.style.use('dark_background')
    plt.figure(figsize = (6,15),dpi = 200)
    ax1 = plt.subplot(1,2,1)
    ax2 = plt.subplot(1,2,2)

    ax1.set_xlabel('Real')
    ax1.set_ylabel('Prediction')
    
    ax2.set_xlabel('Updates')
    ax2.set_ylabel('Cost')
    ax1.plot(y,y,alpha=0.8, color='green',label='Perfect line')

    update = 0
    dense = 0.1
    for i,w,b, y_hat, cost in multiOptimizer:
        if (i == epochs - 1) or (i == -1): #The last update plot
            ax1.scatter(y, y_hat, label='Optimal', alpha=1,s = 0.5 ,edgecolors = 'yellow' ,color='green')
            ax2.plot(update, cost, 'r.', alpha=0.8)
            plt.pause(duration)

        else:
            if update % sampling == 0:  # Plot every sample 
                ax1.scatter(y,y_hat,alpha = dense ,s=0.5,edgecolors = 'white',color = 'grey')
                plt.pause(duration)

            
                ax2.plot(update, cost, 'b.', alpha=0.5)
                plt.pause(duration)


            update += 1

    


    ax1.legend()
    plt.show()

    return w,b


def visualizeWKNN(distances,weights,labels,k,duration,sampling) -> None:
    '''
    \\inputs: 
        distances: sorted distances of the samples
        weights: corresponding weights of the distances
        labels: corresponding classes(or labels) of the distances
        k: the number of nearest neighbors

    '''
    plt.style.use('dark_background')
    plt.figure(figsize = (6,15),dpi = 200)
    plt.xlabel('Distances')
    plt.ylabel('Weights')

    plt.scatter(0,0,color = 'red',s = 5,label = 'Tested point')
    for i in range(len(distances)):
        if i % sampling == 0:
            if k > 0:
                k -= 1
                if labels[i] == 1:
                    plt.scatter(distances[i] + 2,weights[i] + 2,
                                color = 'green',
                                alpha = 0.7,
                                label = 'class 1 k-nearest',
                                s = 3)
                    plt.pause(duration)

                else:
                    plt.scatter(distances[i] - 2,weights[i] - 2
                                ,color = 'green',
                                alpha = 0.7,
                                label = 'class 2 k-nearest',
                                s = 3)
                    plt.pause(duration)

            else:
                if labels[i] == 1:
                    plt.scatter(distances[i] + 2,weights[i] + 2
                                ,color = 'yellow',label = 'class 1'
                                ,alpha = 0.7
                                ,s = 3)
                    plt.pause(duration)

                else:
                    plt.scatter(distances[i] - 2,weights[i] - 2,
                                color = 'White',label = 'class 2'
                                ,alpha = 0.7
                                , s = 3)
                    plt.pause(duration)

    # plt.legend()    
    plt.show()





if '__main__' == __name__:
    main()
