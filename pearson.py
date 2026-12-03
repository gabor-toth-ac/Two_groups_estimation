# -*- coding: utf-8 -*-

import numpy as np

def fisher(x,y):
    return np.atanh(pearson(x, y))


def pearson(x,y):
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xy = np.sum(x*y)
    sum_x2 = np.sum(x**2)
    sum_y2 = np.sum(y**2)
    
    num = n*sum_xy - sum_x*sum_y
    den = np.sqrt(n*sum_x2 - sum_x**2) * np.sqrt(n*sum_y2 - sum_y**2)
    
    return num/den