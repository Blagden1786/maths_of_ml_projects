import numpy as np
import matplotlib.pyplot as plt

# Generate some correlated random data
def corr2cov(p: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Covariance matrix from correlation & standard deviations"""
    d = np.diag(s)
    return d @ p @ d

def generate_rand_data(r,n):
    corr = np.array([[1,r],[r,1]])

    std = np.array([6.0,1.0])
    mean = np.array([0.0,0.0])
    cov = corr2cov(corr, std)

    data = np.random.multivariate_normal(mean, cov, size=n)
    return data

def plot_data(data):
    plt.scatter(data[:, 0], data[:, 1])
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Generated Data')
    plt.show()


# Predictor
loss = lambda x: (x[0]-x[1])**2




# Gradient descent
def gd_step(h, alpha):
    risk = r(h)
    #print(f"Risk: {risk}")

    for i in range(len(h)):
        h[i] -= alpha * dr_dh[i](h)
        #print(f"Gradient: {dr_dh[i](h)}")

    return h

def gd(initial_guess, iterations, step_size):
    h = initial_guess
    for i in range(iterations):
        h = gd_step(h, step_size)
        #print(f"Iteration {i}: h={h}")
    return h


# Run gradient descent
# generate data along sin(2x-1) with perturbation
height = np.random.uniform(0, 5)
freq = np.random.uniform(1, 2)
phase = np.random.uniform(-np.pi, np.pi)
shift=np.random.uniform(-10, 10)

data = [(x, np.cos(2*x) + np.random.normal(0, 0.3)) for x in np.random.uniform(-2*np.pi, 2*np.pi, 600)]

#print(f"Actual line: y = {height}*cos({freq}x+{phase}) + {shift}")
# Function space
# Risk = sum(loss(h(x),y) over (x,y) in data)/n
fs = lambda h,x: h[0]*np.sin(h[1]*x+h[2])+h[3]
df_dh = [lambda h,x: np.sin(h[1]*x+h[2]),
         lambda h,x: h[0]*x*np.cos(h[1]*x+h[2]),
         lambda h,x: h[0]*np.cos(h[1]*x+h[2]),
         lambda h,x: 1.0]


# Empirical risk
r = lambda h: sum([loss([fs(h,x[0]), x[1]]) for x in data], start=0)/len(data)
dr_dh = [lambda h: sum([2*(fs(h,x[0])-x[1])*df_dh[0](h,x[0]) for x in data], start=0)/len(data),
         lambda h: sum([2*(fs(h,x[0])-x[1])*df_dh[1](h,x[0]) for x in data], start=0)/len(data),
         lambda h: sum([2*(fs(h,x[0])-x[1])*df_dh[2](h,x[0]) for x in data], start=0)/len(data),
         lambda h: sum([2*(fs(h,x[0])-x[1])*df_dh[3](h,x[0]) for x in data], start=0)/len(data)]


# Intial guess
h = [1.0, 2.0,0.0,0.0]

output = gd(h, 2000, 0.01)

print(f"Final line: y = {h[0]}*sin({h[1]}x + {h[2]})")

# Plot the final line
plt.scatter(*zip(*data), label='Data Points')
x = np.linspace(-2*np.pi, 2*np.pi, 200)
y = fs(output, x)
plt.plot(x, y, color='red', label='Fitted Line')
plt.xlabel('X1')
plt.ylabel('X2')
plt.title('Fitted Line')
plt.legend()
plt.show()
