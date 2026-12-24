import numpy as np
import pandas as pd


def load_data(path):
    """Read the file and return scaled features X and class matrix Y"""
    data = pd.read_csv(path, sep=";")
    labels = data.iloc[:, 0].to_numpy()
    X = data.iloc[:, 1:].to_numpy(dtype=float)

    smallest = np.min(X)
    largest = np.max(X)
    if largest > smallest:
        X = (X - smallest) / (largest - smallest)
    else:
        X = np.zeros(X.shape)

    classes = np.unique(labels)
    m = X.shape[0]
    d = len(classes)
    Y = np.zeros((m, d))
    for j in range(d):
        Y[:, j] = labels == classes[j]

    return X, Y


def image_data(X, i):
    """Return image i as a black digit on a white square background"""
    p = X.shape[1]
    side = int(np.sqrt(p))
    image = X[i].reshape((side, side))
    return 1.0 - image


def grad_llh(theta, X, Y):
    """Return the gradient of the log-likelihood, without regularization"""
    m, p = X.shape
    d = Y.shape[1]
    parameters = theta.reshape((d - 1, p + 1))

    scores = np.zeros((m, d))
    scores[:, :d - 1] = np.dot(X, parameters[:, 1:].T)
    for j in range(d - 1):
        scores[:, j] = scores[:, j] + parameters[j, 0]

    largest = np.max(scores, axis=1)
    for j in range(d):
        scores[:, j] = scores[:, j] - largest

    values = np.exp(scores)
    totals = np.sum(values, axis=1)
    probabilities = np.zeros((m, d))
    for j in range(d):
        probabilities[:, j] = values[:, j] / totals

    differences = Y[:, :d - 1] - probabilities[:, :d - 1]
    weight_gradient = np.dot(X.T, differences)
    gradient = np.zeros((d - 1, p + 1))
    for j in range(d - 1):
        gradient[j, 0] = np.sum(differences[:, j])
        gradient[j, 1:] = weight_gradient[:, j]

    return gradient.reshape(-1)


def bisection(grad, L, delta):
    """Find a point where the derivative is close to zero"""
    U = L + delta
    while grad(U) < 0:
        U = L + 2.0 * (U - L)

    while U - L > delta:
        M = 0.5 * (L + U)
        derivative = grad(M)
        if derivative < 0:
            L = M
        elif derivative > 0:
            U = M
        else:
            L = M
            U = M

    return float(0.5 * (L + U))


def line_search_BFGS(grad, x0, H0, delta, epsilon):
    """Minimize a function with BFGS and return all visited points"""
    x = np.array(x0, dtype=float)
    H = np.array(H0, dtype=float)
    points = [x.copy()]
    gradient = grad(x)

    while np.linalg.norm(gradient) > epsilon:
        direction = -np.dot(H, gradient)

        def line_grad(alpha):
            """Return the derivative along the current search direction"""
            point = x + alpha * direction
            return float(np.dot(grad(point), direction))

        alpha = bisection(line_grad, 0.0, delta)
        new_x = x + alpha * direction
        new_gradient = grad(new_x)
        points.append(new_x.copy())

        if np.linalg.norm(new_gradient) <= epsilon:
            break

        s = new_x - x
        y = new_gradient - gradient
        sy = np.dot(s, y)

        if sy > 0:
            Hy = np.dot(H, y)
            factor = (sy + np.dot(y, Hy)) / (sy * sy)
            H += factor * np.outer(s, s)
            H -= np.outer(Hy, s) / sy
            H -= np.outer(s, Hy) / sy

        x = new_x
        gradient = new_gradient

    return points


def mlogit(X, Y):
    """Fit the model and return the regularized parameter vector"""
    m, p = X.shape
    d = Y.shape[1]
    n = (d - 1) * (p + 1)
    x0 = np.zeros(n)
    H0 = (d / m) * np.eye(n)
    delta = 0.01
    rho = 0.01 * m
    epsilon = 0.1 * np.sqrt(m * (d - 1) * (p + 1))

    def grad(theta):
        """Return the gradient of the negative regularized log-likelihood."""
        return -grad_llh(theta, X, Y) + rho * theta

    points = line_search_BFGS(grad, x0, H0, delta, epsilon)
    return points[-1]


def mlogit_accuracy(theta, X, Y):
    """Return the fraction of observations with a correct prediction"""
    m, p = X.shape
    d = Y.shape[1]
    parameters = theta.reshape((d - 1, p + 1))

    scores = np.zeros((m, d))
    scores[:, :d - 1] = np.dot(X, parameters[:, 1:].T)
    for j in range(d - 1):
        scores[:, j] = scores[:, j] + parameters[j, 0]

    predictions = np.argmax(scores, axis=1)
    true_classes = np.argmax(Y, axis=1)
    return float(np.mean(predictions == true_classes))


def train_test_split(X, Y, beta, seed):
    """Split X and Y into random training data and remaining test data"""
    m = X.shape[0]
    m_train = round(np.asarray(beta).item() * m)
    generator = np.random.default_rng(seed)
    train_indices = generator.choice(m, size=m_train, replace=False)

    test_mask = np.ones(m, dtype=bool)
    test_mask[train_indices] = False

    X_train = X[train_indices]
    Y_train = Y[train_indices]
    X_test = X[test_mask]
    Y_test = Y[test_mask]
    return X_train, Y_train, X_test, Y_test


def split_mlogit_accuracies(X, Y):
    """Fit on 70 percent of the data and return train and test accuracy"""
    X_train, Y_train, X_test, Y_test = train_test_split(X, Y, 0.7, 123456)
    theta = mlogit(X_train, Y_train)
    train_accuracy = mlogit_accuracy(theta, X_train, Y_train)
    test_accuracy = mlogit_accuracy(theta, X_test, Y_test)
    return train_accuracy, test_accuracy
