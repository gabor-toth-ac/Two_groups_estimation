# -*- coding: utf-8 -*-

import numpy as np


def pos_def(A) -> bool:
    eig = np.linalg.eigvals(A)
    if (eig > 0).all():
        return True
    else:
        return False
    
def pos_sem_def(A) -> bool:
    eig = np.linalg.eigvals(A)
    if (eig >= 0).all():
        return True
    else:
        return False
    
def regime(J) -> str:
    M = J.shape[0]
    eig = np.linalg.eigvals(np.eye(M) - J)
    if (eig > 0).all():
        return 'High'
    elif (eig >= 0).all():
        return 'Critical'
    else:
        return 'Low'