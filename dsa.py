import numpy as np
import matplotlib.pylab as  plt

def sigmoid(x):
    return 1/(1+np.exp(-x))
def relu(x):
    return np.maximum(0,x)

x1=np.array([1, 2])
w1=np.array([[0.1,0.3,0.5],[0.2,0.4,0.6]])
w2=np.array([[0.1,0.3],[0.2,0.4],[0.3,0.5]])
w3=np.array([[0.1,0.2],[0.3,0.4]])
z1=np.array([0.3, 0.2, 0.1])
z2=np.array([0.1,0.2])
z3=np.array([0.5,0.1])

y1=np.dot(x1,w1)+np.dot(1,z1)
x2=relu(y1)
y2=np.dot(x2,w2)+np.dot(1,z2)
x3=relu(y2)
y3=np.dot(x3,w3)+np.dot(1,z3)
x_r=relu(y3)

print(x_r)






