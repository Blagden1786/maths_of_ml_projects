import numpy as np

#reverse mode autodifferentiation
class Var:
    def __init__(self, value):
        self.value = value
        self.children = []
        self.grad_value = None

    def grad(self):
        if self.grad_value is None:
            self.grad_value = sum(weight * var.grad()
                                  for weight, var in self.children)
        return self.grad_value

    def __add__(self, other):
        z = Var(self.value + other.value)
        self.children.append((1.0, z))
        other.children.append((1.0, z))
        return z

    def __mul__(self, other):
        z = Var(self.value * other.value)
        self.children.append((other.value, z))
        other.children.append((self.value, z))
        return z

    def __repr__(self):
        return f"Var(value={self.value})"

    def copy(self):
        return Var(self.value)

# Functions
def sin(x):
    out = Var(np.sin(x.value))
    x.children.append((np.cos(x.value), out))
    return out
def cos(x):
    out = Var(np.cos(x.value))
    x.children.append((-np.sin(x.value), out))
    return out
def exp(x):
    out = Var(np.exp(x.value))
    x.children.append((np.exp(x.value), out))
    return out
def sigmoid(x):
    out = Var(1/(1+np.exp(-x.value)))
    x.children.append((out.value*(1-out.value), out))
    return out

# Gradient descent
def gd_step(x:list[Var], f, alpha, iteration=0):
    z= f(x)
    print(f(x))
    z.grad_value = 1.0
    print(f"∇f(x_{iteration})={[i.grad() for i in x]}")
    for i in range(len(x)):
        x[i].value -= alpha * x[i].grad()
    return [x[i].copy() for i in range(len(x))]

def gd(x:list[Var],f,iter:int, step_size=0.1):
    #print("Starting gradient descent")
    #print(f"x_0={[i.value for i in x]}")
    for i in range(iter):
        x = gd_step(x,f,step_size, i)
        #print(f"x_{i}={[i.value for i in x]}")
    return x

'''
x_0 = [Var(0),Var(0)]
f = lambda t : sin(t[0])*cos(t[1])

x = gd(x_0,f,1000)
print(x)
'''
# Example
def loss(x:list[Var]):
    z = (x[0] + Var(-1)*x[1])*(x[0] + Var(-1)*x[1])
    x[0].children.append((Var(2)*(x[0] + Var(-1)*x[1]), z))
    x[1].children.append((Var(-2)*(x[0] + Var(-1)*x[1]), z))
    return z


data = [(x,x**2) for x in np.linspace(-2, 2, 25)]

print(data)

h_0 = [Var(1), Var(1), Var(0)]

nn = lambda h,x: h[0]*sigmoid(h[1]*x + h[2])

loss = [lambda h, i=i: (nn(h, Var(data[i][0])) + Var(-1) * Var(data[i][1])) *
        (nn(h, Var(data[i][0])) + Var(-1) * Var(data[i][1])) for i in range(len(data))]

f = lambda h: Var(1/len(data))*sum([l(h) for l in loss], start=Var(0))

print(f(h_0))

h = gd(h_0, f, 1000, 0.01)
print(h)
