import numpy as np
import matplotlib.pyplot as plt
import data as db
import lossfunc as lf
import algo as alg



N, d = 500, 20
rng = np.random.default_rng(0)
w_true = rng.uniform(-2, 2, size=d)
X, y = db.make_regression(N, w_true, 0.1, rng)
w_init = rng.uniform(-1, 1, size=d)
delta, max_iters = 1.0, 500  
X_test, y_test = db.make_regression(1000, w_true, 0.0, rng)

w_esthuber = alg.gradient_descent(X, y, w_init, delta, step_size=0.1, max_iters=max_iters)

w_estmco = alg.gradient_descent(X, y, w_init, np.inf, step_size=0.1, max_iters=max_iters)

mse
