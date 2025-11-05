import numpy as np

def decomposicao_lu_pseudo_codigo_aula(n,A):

    L = np.zeros((n, n))
    U = np.zeros((n, n))

    L[0,0] = 1.0
    U[0,0] = A[0,0]
    for j in range(1, n):
        U[0,j] = A[0,j]
        L[j,0] = A[j,0] / U[0,0]

    for i in range (1,n-1):
        L[i,i] = 1
        sum = 0.0
        for k in range (0,i):
            sum = sum + L[i,k] * U[k,i]
        U[i,i] = A[i,i] - sum
        for j in range (i+1,n):
            sum1 = 0.0
            sum2 = 0.0
            #adaptacao dos somatorios do pseudo-codigo
            for k in range (0,i):
                sum1 = sum1 + L[i,k] * U[k,j]
                sum2 = sum2 + L[j,k] * U[k,i]
            U[i,j] = A[i,j] - sum1 /L[i,i]
            L[j,i] = (A[j,i] - sum2) / U[i,i]

    L[n-1][n-1] = 1.0  
    sum3 = 0.0
    for k in range (0,n-1):
        sum3 = sum3 + L[n-1,k] * U[k,n-1]
    U[n-1][n-1] = A[n-1][n-1] - sum3
    return L, U
    

def substituicao_progressiva(L, b):
    """
    Resolve o sistema L*y = b para y (triangular inferior).
    """
    n = L.shape[0]
    y = np.zeros(n)
    
    for i in range(n):
        soma = 0.0
        for j in range(i):
            soma += L[i,j] * y[j]
        y[i] = (b[i] - soma) / L[i,i]
        
    return y

def substituicao_retroativa(U, y):
    """
    Resolve o sistema U*x = y para x (triangular superior).
    """
    n = U.shape[0]
    x = np.zeros(n)
    
    for i in range(n - 1, -1, -1): # Loop de n-1 até 0
        soma = 0.0
        for j in range(i + 1, n):
            soma += U[i,j] * x[j]
        x[i] = (y[i] - soma) / U[i,i]
        
    return x

def inverter_matriz_com_lu(A):
    """
    Função principal que calcula a inversa de A usando LU.
    """
    n = A.shape[0]
    
    # Obtem a decomposição LU da sua função

    L, U = decomposicao_lu_pseudo_codigo_aula(n, A)


    # Cria a matriz identidade
    I = np.identity(n)
    
    # Cria uma matriz vazia para a inversa
    A_inversa = np.zeros((n, n))

    #  Resolve o sistema para cada coluna da identidade
    for j in range(n):
        b = I[:, j]
        y = substituicao_progressiva(L, b)
        x = substituicao_retroativa(U, y)        
        A_inversa[:, j] = x
        
    return A_inversa
