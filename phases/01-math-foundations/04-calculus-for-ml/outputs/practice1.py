def numeriacl_def(f,x,h = 1e-7):
    return (f(x+h)-f(x-h))/(2*h)

def f(x):
    return x**3

x = 2
def f3(x):
    return numeriacl_def(f2,x)

def f2(x):
    return numeriacl_def(f1,x) #2nd derivative

def f1(x):
    return numeriacl_def(f,x) #1st derviative

f_dash = f1(x)
print(F" original : 12 & output : {f_dash}") 
f_dash_dash= f2(x)
print(F" original : 12 & output : {f_dash_dash}") 
f_d_d_d = f3(x)
print(F" original : 6 & output : {f_d_d_d}") 

