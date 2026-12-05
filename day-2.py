# covers topic - ReLU , bias and broadcasting
class vector:
  def __init__(self,data):
    self.data = list(data)
    self.size = len(data)
    
  def __repr__(self):
    return print(f"vector ({self.data})")
  
  def __add__ (self,other):
    return vector([a + b for a,b in zip(self.data , other.data)])
  
  def __sub__ (self,other):
    return vector([a - b for a,b in zip(self.data , other.data)])
  
  def __mul__ (self, other):
    return vector(a*b for a,b in zip(self.data , other.data))
  
  def dot(self, other):
    return sum([a * b for a,b in zip(self.data, other.data)])
  
  def magnitude (self):
    return sum([x**2 for x in self.data]) ** 0.5
  
class matrix:
  def __init__ (self, data):
    self.data = [list(row) for row in data]
    self.row = len(self.data)
    self.col = len(self.data[0])
    self.shape = (self.row , self.col)
    
  def __repr__ (self):
    rows_str = "\n  ".join(str(row) for row in self.data)
    return f"Matrix({self.shape}):\n  {rows_str}"
    
  def __add__ (self, other):
    return matrix([[self.data[i][j] + other.data[i][j] for j in range(self.col)] for i in range(self.row)])
  
  def __sub__ (self, other):
    return matrix([self.data - other.data for j in range(self.col) for i in range(self.row)])
  
  def scalar_multiply(self,scalar):
    return matrix([self.data[i][j] * scalar for j in range(self.col) for i in range(self.row)])
  
  def element_wise_multiplication (self, other):
    return matrix([self.data[i][j] * other.data[i][j] for j in range(self.col) for i in range(self.row)])
  
  def __matmul__ (self,other):
    return matrix([[sum(self.data[i][k] * other.data[k][j] for k in range(self.col)) for j in range(other.col)] for i in range(self.row)])
  
  def transpose (self):
    return matrix([[self.data[j][i] for j in range(self.row)] for i in range(self.col)])
  
  def determinant(self):
    # if matrix is of 1X1 then directly the number will be displayed 
    if self.shape == (1,1):
      return self.data[0][0]
    
    # if matrix is of 2X2 then simple ad - bc will be applied
    if self.shape  ==  (2,2):
      return (self.data[0][0] * self.data[1][1]) - (self.data[0][1] * self.data[1][0])
    
    # if matrix is larger like 3X3 we calculate using minor matrix
    det = 0
    for j in range(self.col):
      minor = matrix([[self.data[i][k] for k in range(self.col) if k!=j] for i in range(1,self.row)])
      det += ((-1) ** j) * self.data[0][j] * minor.determinant()
    return det  
  
  
  def inverse_2X2 (self):
    det = self.determinant()
    if det == 0:
      raise ValueError("Matrix is singular , no inverse exist")
    return matrix([[self.data[1][1] / det , -self.data[0][1]], [-self.data[1][0] , self.data[0][0]]])
  
  @staticmethod 
  def identity(n):
    return matrix([[1 if i==j else 0 for j in range(n)] for i in range(n)])
  
A = matrix([[1, 2], [3, 4]])
B = matrix([[5, 6], [7, 8]])

print(f"A+B = {(A+B).data}")
print(f"Matrix multiplication A @ B = {A @ B}.data")
print(f"A^T = {A.transpose().data}")
print(f"det(A) = {A.determinant()}")
print(f"A^-1 = {A.inverse_2X2()}")

I = matrix.identity(2)
print(f"A @ A^-1 = {(A @ A.inverse_2X2()).data}")

import random

inputs = matrix([[0.5], [0.8], [0.2]])
# random.uniform generates decimal number between -1 and 1
weights = matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = matrix([[0.1], [0.1]])
def relu_matrix(m):
  return matrix([[max(0,val) for val in row] for row in m.data])

pre_activation = (weights @ inputs) + bias
output = relu_matrix(pre_activation)

print(f"input shape = {inputs.shape}")
print(f"weight shape = {weights.shape}")
print(f"output shape = {output.shape}")
print(f"output = {output.data}")    

#______________________________________________________
# using numpy 
import numpy as np

A = np.array([[1,2] ,[3,4]])
B = np.array([[5,6] , [7,8]])

print("A+B \n" , A + B)
print("A * B (element wise)= \n" , A * B)
print("A @ B (matrix multiplication) = \n " , A @ B)
print("A^T = \n" , A.T)
print("det(A) = \n" , np.linalg.det(A))
print("A^-1 = \n" , np.linalg.inv(A))
print("I = \n" , np.eye(3))

input = np.random.randn(3,1) # 3 row and 1 col
weight = np.random.randn(2,3) # 2 row and 3 col
bias =  np.array([[0.1], [0.1]])
output = np.maximum(0, (weight @ input) + bias )

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")

matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
