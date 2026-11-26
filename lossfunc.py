import numpy as np
import matplotlib.pyplot as plt

def huber(r, delta):
    """
    r : ndarray (N,)
    """
    h = np.where(np.abs(r) <= delta, 0.5*r**2, delta*(np.abs(r)-0.5*delta))  
    return h

def deriv_huber(r, delta):

    """
    r : ndarray (N,)
    """
    h = np.where(np.abs(r) <= delta, r, delta*np.sign(r))  
    return h

def huber_loss(X, y, w, delta):
    """
    X : ndarray (N, d)
    y : ndarray (N,)
    w : ndarray (d,)
    """
    r = y - X @ w                                                                   #############Question 2.c merci pour l'astuce
    loss = np.sum(huber(r, delta)) / y.shape[0]
    return loss


def huber_grad(X, y, w, delta):
    r = y - X @ w
    grad = -X.T @ deriv_huber(r, delta)    
    return grad



if __name__ == "__main__":
    ########### Question 2.a
    r = np.linspace(-4, 4, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(r, 0.5 * r**2, label="quadratique")
    axes[0].plot(r, huber(r, 1.0), label="Huber, delta = 1.0")
    axes[0].set_xlabel("résidu r")
    axes[0].set_title("Fonction de perte")
    axes[0].legend()

     ########### Question 2.b

    axes[1].plot(r, r, label="quadratique")
    axes[1].plot(r, deriv_huber(r, 1.0), label="Huber, delta = 1.0")
    axes[1].set_xlabel("résidu r")
    axes[1].set_title("Dérivée (influence d'un point)")
    axes[1].legend()
    plt.savefig("figure2.png")






# axes[1] : meme chose avec les derivees (question 2(b))