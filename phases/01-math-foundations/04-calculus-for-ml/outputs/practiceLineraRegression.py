import random
print("Linerae Regression y = 2x+1")
print("/n"+"="*50)

random.seed(42)
x_test = [1.0,2.0,3.0,4.0,5.0]
y_test = [3.0,5.0,7.0,9.0,11.0]
w = random.gauss(0,1)
b = random.gauss(0,1)
lr = 0.01
epoch = 1500
for i in range(epoch):
     dw = 0
     db = 0
     totalLoss = 0
     for x,y in zip(x_test,y_test):
         pred = x*w+b
         error = (pred - y)
         totalLoss = error **2
         dw += 2* error *x
         db += 2*error
         
     dw/= len(x_test)
     db/= len(x_test)
     totalLoss/=len(x_test)
     w-=lr*dw
     b-=lr*db  
     if i % 40 == 0 or i == 199:
        print(f"epoch {i:3d}  w={w:.4f}  b={b:.4f}  loss={totalLoss:.6f}")

print(f"\nLearned: y = {w:.2f}x + {b:.2f}")
print(f"Actual:  y = 2x + 1")
         
    