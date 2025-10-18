import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Generating some data
x_min = -2
x_max = 2
y_min = -2
y_max = 2

c = 0
m = 1
decision_boundary = lambda x: x[1] - x[0]**2 > -1

# Generate the data and its labels
def gen_data(num = 100):
    Xs = np.array([[random.uniform(x_min,x_max) for _ in range(num)],
                   [random.uniform(y_min,y_max) for _ in range(num)]])

    Ys = np.array([int(decision_boundary([Xs[0][i], Xs[1][i]])) for i in range(num)])

    return Xs, Ys

# Plot data
def plot_data(points, labels):
    # Colours
    c1 = (0, 0, 1.0, 1.0)
    c2 = (1.0, 0, 0, 1.0)

    # assign colormap and shape
    colormap = np.array([c1, c2])

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.scatter(points[0], points[1], c=colormap[labels])
    plt.show()

# Classify New Points with kNN
def k_NN(x:tuple[float, float], data:np.array, labels:np.array, k:int=1):
    # Distance function
    d = lambda x, y: np.sqrt(sum([(x[i]-y[i])**2 for i in range(len(x))]))

    distances = np.zeros(len(data[0]))

    for i in range(distances.size):
        distances[i] = d(x, (data[0][i], data[1][i]))

    # Take minimum k labels
    sorted_indices = sorted([i for i in range(distances.size)], key=lambda i: distances[i])
    k_min_indices = sorted_indices[0:k]
    labels_k_min = [labels[i] for i in k_min_indices]

    # Label x by taking the most common one
    x_label = max(set(labels_k_min), key=labels_k_min.count)
    return x_label


# Plot the decision boundary
def plot_boundary(data, labels, k, extra_points=[[],[]]):
    x_min, x_max = data[0].min() - 1, data[0].max() + 1
    y_min, y_max = data[1].min() - 1, data[1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    # Classifiers
    Z = np.array([k_NN((xx[i, j], yy[i, j]), data, labels, k) for i in range(xx.shape[0]) for j in range(xx.shape[1])])

    # Create color maps
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    # Put the result into a color plot
    Z = Z.reshape(xx.shape)
    plt.figure()
    plt.pcolormesh(xx, yy, Z, cmap=cmap_light)

    # Plot also the training points
    plt.scatter(data[0], data[1], c=labels, cmap=cmap_bold)
    plt.scatter(extra_points[0], extra_points[1])
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f"{k}-Nearest Neigbours Boundary")
    plt.show()


# Cross Validation
def v_fold_validation_kNN(folds, data, labels, k):
    fold_size = int(len(labels)/folds)
    mrisk = np.zeros(folds)

    for i in range(folds):
        test_data = np.array([data[0][i*fold_size:(i+1)*fold_size], data[1][i*fold_size:(i+1)*fold_size]])
        test_labels = labels[i*fold_size:(i+1)*fold_size]

        # Training data
        training_data = np.array([list(data[0][:i*fold_size])+ list(data[0][(i+1)*fold_size:]), list(data[1][:i*fold_size])+ list(data[1][(i+1)*fold_size:])])
        training_labels = np.array(list(labels[:i*fold_size])+ list(labels[(i+1)*fold_size:]))

        # Compute misclassification risk
        test = [k_NN((test_data[0][i], test_data[1][i]), training_data, training_labels, k) != test_labels[i] for i in range(len(test_labels))]
        mrisk[i] = sum(test)*(1/fold_size)
    print(f"{k} has misclassification risk {np.mean(mrisk)}")
    return np.mean(mrisk)

def v_fold_validation(folds, data, labels):
    opt_k = 1
    opt_value = v_fold_validation_kNN(folds, data, labels, opt_k)

    for k in range(2, 10):
        k_value = v_fold_validation_kNN(folds, data, labels, k)
        if k_value < opt_value:
            opt_k = k
            opt_value = k_value

    return opt_k

Xs, Ys = gen_data(800)
k = v_fold_validation(5, Xs, Ys)

plot_boundary(Xs, Ys, k)
