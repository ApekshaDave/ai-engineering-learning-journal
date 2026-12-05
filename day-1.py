class student: # student is a class and student1 and student2 are two objects of class student
  def __init__ (self, name , age):  #__init__ -- to initialise this is a default 
    self.name = name # this will be called as student1.name
    self.age = age   # this will be called as student2.age
    print(f"name - {self.name} and age - {self.age}")
    
student1 = student('Priya', 22) 

class rectangle: 
  def __init__ (self, length, width):
    self.length = length
    self.width = width
    # In initialize constructor never use return statement.
    # this is used to define the attributes of the class
    
  def area(self):
    return self.length * self.width
    
rectangle1 = rectangle(5,3)
print(rectangle1.area())

numbers = [2,4,6,8,10]
print([x**2 for x in numbers])

numbers2 = list(range(1,11,1))
print(numbers2)
print([x for x in numbers2 if x%2==0])

a = [2, 4, 6, 8]
b = [1, 3, 5, 7]

result = [x+y for x,y in zip(a,b)]
print(result)

result2 = [x*y for x,y in zip(a,b)]
print(result2)

class numbers:
  def __init__ (self, number):
    self.number = number
    
  def __add__ (self,other):
    return self.number + other.number
  
  def __sub__ (self,other):
    return self.number - other.number
  
  def __mul__(self,other):
    return self.number * other.number
  
a = numbers(10)
b = numbers(20)

print(a + b)
print(a - b)
print(a * b)

class vector: 
  def __init__(self,component):
    self.component = component
    self.dim = len(component)
    
  def __add__ (self, other):
    return vector([a+b for a,b in zip(self.component, other.component)])
  
  def __sub__(self,other):
    return vector([a-b for a,b in zip(self.component, other.component)])
  
  def dot(self , other):
    return sum([a*b for a,b in zip(self.component, other.component)])#We first multiple the same elements from both vectors then add them
  
  def magnitude(self):
    return sum([x**2 for x in self.component])**0.5
  
  def normalize(self):
    mag = self.magnitude() 
    return vector([x / mag for x in self.component])
  
  def cosine_similarity (self,other):
    return self.dot(other)/(self.magnitude() * other.magnitude())
  
  def __repr__(self):
    return f"vector({self.component})" 

a = vector([1,2,3])
b = vector([4,5,6])

print(f"a+b = {a+b}")
print(f"a.b = {a.dot(b)}")
print(f"magnitude of a = {a.magnitude():.4f} ")
print(f"magnitude of b = {b.magnitude():.4f} ")
print(f"cosine-similarity = {a.cosine_similarity(b):.4f}")    
    
    
#_______________________________________________________________#

class matrix:
  def __init__ (self,rows):
    self.rows = [list(row) for row in rows] 
    
    # make each row in the matrix a list
    self.shape = (len(self.rows) , len(self.rows[0])) 
    
    # 1. calculate the number of rows in a matrix - no of rows
    # 2. calculate the number of element in each row - no of columns
    # We are solving matrix multiplication A*v here A is a matrix and v is a vector
    # Here i tells row, j tells column and k helps in moving through the element when multiply row and column    
    # matrix 2X2 [[1, 2],[3, 4]]                                             
  def __matmul__(self, other):
    if isinstance(other,vector): #this tells if other object is a vector then TRUE otherwise FALSE
      return vector([sum([self.rows[i][j] * other.component[j] for j in range(self.shape[1])]) for i in range(self.shape[0])])
    
    # matrix X matrix multiplication
    
    
import random

random.seed(42)

weights = matrix([[random.gauss(0,0.1) for _ in range(3)] for _ in range(2)]) 
input_vector = vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"input (3D) - {input_vector}")
print(f"output vector (2D) - {output}")
print("this is what neural network layer does -- matrix multiplication.")    

import numpy as np

a = np.array([1,2,3] , dtype=float)
b = np.array([4,5,6] ,dtype= float)

print(f"a + b = {a + b}")
print(f"a . b = {np.dot(a,b)}")
print(f"|a| = {np.linalg.norm(a)}")
print(f"cosine_similarity = {np.dot(a,b) / np.linalg.norm(a) * np.linalg.norm(b)}")

# Making neural network using numpy
W = np.random.randn(2,3) *0.1 #weights for matrix of 2X3
x = np.array([1.0, 0.5, -0.3])
output = W @ x

print(f"Wx = {output}")

# Rank of matrix A
A = np.array([[1,2] , [3,4]])
print(f"Rank = {np.linalg.matrix_rank(A)}")

# Projection of a on b
a = np.array([3,4])
b = np.array([1,0])
proj = (np.dot(a,b) / np.dot(b,b)) *b 
print(f"Projection of {a} on {b} is {proj}")

# QR decomposition
Q,R = np.linalg.qr(np.random.randn(3,3))
print(f"Q is orthogonal: {np.allclose(Q @ Q.T, np.eye(3))}") # np.eye(3) - creates identity matrix of 3X3, Q.T is transpose of Q
print(f"R is upper triangular: {np.allclose(R, np.triu(R))}") # np.triu(R) - make the lower triangle zero and only upper triangle remains
# np.allclose compares the two condition

# Automatic Differentiation (Autodiff)
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0,0.0,0.0])

similarity = torch.dot(x, y)
similarity.backward() #Calculate gradient using differentiation and chain rule

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"dot product = {similarity.item():.4f}")
print(f"d(dot)/dx = {x.grad}")

