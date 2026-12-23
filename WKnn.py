import numpy as np
import matplotlib.pyplot as plt


def WeightedKNN(x_train, y_train, x_point, k) -> int:
    '''
    \\inputs:
        x_train: the features array
        y_train: class labels (Must be binary classes data and encoded as -1 and 1)
        x_point: the row data(point) we want to classify
        k: the number of the nearest points we consider in judge

    \\outputs:
        tuple of:
        0: predicted class
        1: K indexes is the dataset
        2: k distances 
        3: class one weight
        4: class two weight
        5: distances
        
    '''
    if k < 1 or k > len(x_train):
        raise ValueError(f'k must be between 1 and {len(x_train)}')

    n_samples = len(x_train)

    ##Calculate the Euclidean distance via broadcast and vectorization
    distances = np.sqrt(np.sum((x_train - x_point) ** 2, axis=1))

    ##Sort the distances and its indexes
    sortedDistIdx = np.argsort(distances) #Indexes
    sortDist = np.sort(distances) #Distances
    sortLabels = y_train[sortedDistIdx]
    allWeights = 1 / (sortDist + 1e-10)
    ##Find the k-nearest neighbors
    knn_idx = sortedDistIdx[:k]   #its indexes to find its corresponding y 
    knn_distances = sortDist[:k] #the actual k nearest distances

    #Finding the k-nearest neighbors labels
    knn_labels = y_train[knn_idx]

    # print('Distances:')
    # print(distances)
    # print()

    # print('Sorted Distances:')
    # print(sortDist)
    # print()

    # print('Sorted Index')
    # print(sortedDistIdx)
    # print()


    print('K nearest indexes')
    print(knn_idx)
    print()

    weights = 1 / (knn_distances + 1e-10)

    print('weights:')
    print(weights)
    print()

    print('WKNN classes:')
    print(knn_labels)
    print()


    ##Calculate the highest class weight
    fire_score = 0
    not_fire_score = 0

    for i in range(k):
        if knn_labels[i] == 1:
            fire_score = fire_score + weights[i]
        else:
            not_fire_score = not_fire_score + weights[i]

    print(f'Fire class weight: {fire_score}')
    print(f'Not fire class weight: {not_fire_score}')
    ##Assign class
    if fire_score > not_fire_score:
        prediction = 1
    else:
        prediction = -1


    return prediction, distances, allWeights, sortLabels

