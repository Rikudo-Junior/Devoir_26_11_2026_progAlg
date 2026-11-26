import numpy as np
import matplotlib.pyplot as plt

def make_regression(N, w_true, contamination, rng):
    noise = rng.standard_normal(size = N)
    u_vect = rng.uniform(0, 1, size = N)
    mask = u_vect < contamination
    counter = 0
    for j in mask :
        if j == True :
            counter += 1
    noise[mask] = rng.normal(0, 20, size = counter)
    nombre = np.arange(20)
    diff = np.abs(nombre[:, None]-nombre[None, :])
    C = 0.5**diff
    X = rng.multivariate_normal(np.zeros_like(w_true), C, size = N)
    y = X @ w_true + noise
    return X, y


if __name__ == "__main__":
    N, d = 500, 20
    rng = np.random.default_rng(0)
    w_true = rng.uniform(-2, 2, size=d)
    X, y = make_regression(N, w_true, 0.1, rng)
    plt.figure()
    plt.plot(X @ w_true, y, ls="", marker="o", alpha=0.5)
    plt.xlabel("x^T@w^*")
    plt.ylabel("y")
    plt.title("Données contaminées à 10 %")
    plt.savefig("figure1.png")
    
