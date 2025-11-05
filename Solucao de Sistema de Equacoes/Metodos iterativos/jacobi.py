import numpy as np
import scipy.linalg as la
def jacobi(num_icognitas,A,b,tol,maxit):
    x0 = np.zeros(num_icognitas)
    for i in range(num_icognitas):
        x0[i] = b[i]/A[i][i]
    x = np.zeros(num_icognitas)
    while maxit > 0:
        for i in range(num_icognitas):
            soma = 0.0
            for j in range(num_icognitas):
                if j != i:
                    soma += A[i][j] * x0[j]
            x[i] = (b[i] - soma) / A[i][i]

        if not np.all(np.isfinite(x)):
            return x0, f"Falha: Valores não finitos encontrados na iteração."
        erro = np.linalg.norm(x - x0, np.inf)
        if erro < tol:
            return x
        maxit -= 1
        x0 = np.copy(x)
    
    return x, f"Falha: Método não convergiu após {maxit} iterações."