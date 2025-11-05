import numpy as np
import scipy.linalg as la

def gauss_seidel_relaxamento(num_icognitas,A,b,tol,maxit,w=1.5):
    x0 = np.zeros(num_icognitas)
    for i in range(num_icognitas):
        x0[i] = b[i]/A[i][i]
    x = np.zeros(num_icognitas)
    while maxit > 0:
        for i in range(num_icognitas):
            soma_novos = 0.0 
            for j in range(i): 
                soma_novos += A[i, j] * x[j]
                
            soma_antigos = 0.0 
            for j in range(i + 1, num_icognitas): 
                soma_antigos += A[i, j] * x0[j]
                
            x_gs = (b[i] - soma_novos - soma_antigos) / A[i, i]
            x[i] = (1.0 - w) * x0[i] + w * x_gs

        if not np.all(np.isfinite(x)):
            return x0, f"Falha: Valores não finitos encontrados na iteração."
        erro = np.linalg.norm(x - x0, np.inf)
        if erro < tol:
            return x
        maxit -= 1
        x0 = np.copy(x)
    
    return x, f"Falha: Método não convergiu após {maxit} iterações."

