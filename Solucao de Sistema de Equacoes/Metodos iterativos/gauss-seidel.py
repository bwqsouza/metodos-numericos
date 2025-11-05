import numpy as np
import scipy.linalg as la

def gauss_seidel(num_icognitas,A,b,tol,maxit):
    x0 = np.zeros(num_icognitas)
    for i in range(num_icognitas):
        x0[i] = b[i]/A[i][i]
    x = np.zeros(num_icognitas)
    while maxit > 0:
        for i in range(num_icognitas):
            soma_novos = 0.0 # Soma com os valores já atualizados (j < i)
            for j in range(i): # Loop de j=0 até i-1
                soma_novos += A[i, j] * x[j]
                
            soma_antigos = 0.0 # Soma com os valores da iteração anterior (j > i)
            for j in range(i + 1, num_icognitas): # Loop de j=i+1 até n-1
                soma_antigos += A[i, j] * x0[j]
                
            # Calcula o novo x[i] usando as duas somas
            x[i] = (b[i] - soma_novos - soma_antigos) / A[i, i]

        if not np.all(np.isfinite(x)):
            return x0, f"Falha: Valores não finitos encontrados na iteração."
        erro = np.linalg.norm(x - x0, np.inf)
        if erro < tol:
            return x
        maxit -= 1
        x0 = np.copy(x)
    
    return x, f"Falha: Método não convergiu após {maxit} iterações."


