import numpy as np

f = lambda x: (x-1)**6

df_dx = lambda x: 6 * (x - 1)**5

def gd_step(x, alpha):
    x_next = x - alpha * df_dx(x)

    return x_next

def gd_k(initial_guess, k):
    x = initial_guess
    for i in range(k):
        x = gd_step(x, 0.01)
        #print(f"Iteration {i}: x={x}, f(x)={f(x)}")
    return x


def gd_cauchy(initial_guess):
    x = initial_guess
    i= 0
    while True:
        i += 1
        x_next = gd_step(x, 0.01)
        #print(f"Iteration {i}: x={x}, f(x)={f(x)}")
        if abs(x_next - x) < 1e-10:
            #print(f"Converged at iteration {i}: x={x_next}, f(x)={f(x_next)}")
            return x_next
        x = x_next

def gd_grad(initial_guess):
    x = initial_guess
    while abs(df_dx(x)) > 1e-6:
        x = gd_step(x, 0.01)
        #print(f"x={x}, f(x)={f(x)}")
    return x

if __name__ == "__main__":
    initial_guess = 0.0
    print("Running gradient descent with fixed number of iterations:")
    print("Minimum found at:", gd_k(initial_guess, 1000))

    print("\nRunning gradient descent with Cauchy condition:")
    print("Minimum found at:", gd_cauchy(initial_guess))

    print("\nRunning gradient descent with gradient condition:")
    print("Minimum found at:", gd_grad(initial_guess))
