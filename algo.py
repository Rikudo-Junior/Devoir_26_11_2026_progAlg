import numpy as np
import matplotlib.pyplot as plt
import data as db
import lossfunc as lf

def gradient_descent(X, y, w_init, delta, step_size, max_iters):
    w = w_init.copy()
    history = np.empty(max_iters)
    gradient = lf.huber_grad(X, y, w, delta)
    for i in range(max_iters):
        history[i] = lf.huber_loss(X, y, w, delta)
        w -= step_size * gradient

    return history, w

def gradient_descent_momentum(X, y, w_init, delta, step_size, max_iters, momentum=0.9):
    w = w_init.copy()
    m = np.zeros_like(w)
    history = np.empty(max_iters)
    gradient = lf.huber_grad(X, y, w, delta)
    for i in range(max_iters):
        history[i] = lf.huber_loss(X, y, w, delta)
        m = momentum * m + (1- momentum) * gradient 
        w -= step_size * m

    return history, w           

def mini_batch_sgd_momentum(X, y, w_init, delta, step_size, max_iters, batch_size, rng, momentum=0.9):
    w = w_init.copy()
    m = np.zeros_like(w)
    history = np.empty(max_iters)
    B = np.arange(1, X.shape[0] + 1)
    for i in range(max_iters):
        gradient_batch = np.sum(lf.huber(y - X @ w, delta))  / len(B)
        history[i] = lf.huber_loss(X, y, w, delta)
        m = momentum * m + (1- momentum) * gradient_batch
        w -= step_size * m
        B = np.random.choice(B, size=batch_size, replace=True)

    return history, w

if __name__ == "__main__":
    N, d = 500, 20
    rng = np.random.default_rng(0)
    w_true = rng.uniform(-2, 2, size=d)
    X, y = db.make_regression(N, w_true, 0.1, rng)
    w_init = rng.uniform(-1, 1, size=d)
    delta, max_iters, batch_size = 1.0, 500, 32
    step_sizes = [1e-3, 1e-2, 1e-1, 1.0]
    plt.figure(figsize=(6, 4))
    for eta in step_sizes:
        rng = np.random.default_rng(1)
        history, w = gradient_descent(X, y, w_init, delta, eta, max_iters)
        plt.semilogy(history, label=f"eta={eta}")
        plt.xlabel("Iteration k")
        plt.ylabel("H(w^(k))")
        plt.title("Convergence pour GD")
        plt.legend()
        plt.savefig("Convergence_GD.png")

    plt.figure(figsize=(6, 4))
    for eta in step_sizes:
        rng = np.random.default_rng(1)
        history, w = gradient_descent_momentum(X, y, w_init, delta, eta, max_iters, momentum=0.9)
        plt.semilogy(history, label=f"eta={eta}")
        plt.xlabel("Iteration k")
        plt.ylabel("H(w^(k))")
        plt.title("Convergence pour GD-m")
        plt.legend()
        plt.savefig("Convergence_GD-m.png")

    plt.figure(figsize=(6, 4))
    for eta in step_sizes:
        rng = np.random.default_rng(1)
        history, w =  mini_batch_sgd_momentum(X, y, w_init, delta, eta, max_iters, batch_size, rng, momentum=0.9)
        plt.semilogy(history, label=f"eta={eta}")
        plt.xlabel("Iteration k")
        plt.ylabel("H(w^(k))")
        plt.title("Convergence pour Mini-batch SGD-m")
        plt.legend()
        plt.savefig("Convergence_minibatch.png")

    


