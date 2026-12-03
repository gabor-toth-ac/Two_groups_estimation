# -*- coding: utf-8 -*-

import numpy as np
import sampling
import pos_def as pd
import pearson

def estimate(J, N_vec, sample_size):
    N1 = N_vec[0]
    N2 = N_vec[1]
    N = N1+N2
    interval = 10*N
    
    sample = sampling.generate_sample(J, N_vec, N, sample_size, interval)

    s = np.zeros((2,2))
    for t in range(sample_size):
        s1 = np.sum(sample[0:N1,t])
        s2 = np.sum(sample[N1:N1+N2,t])
        s[0,0] += s1**2
        s[1,1] += s2**2
        s[0,1] += s1*s2

    s[1,0] = s[0,1]    
    s /= sample_size
    
    #high
    s_inv = np.linalg.inv(s)
    N_mat_sqrt= np.zeros((2,2))
    N_mat_sqrt[0,0] = np.sqrt(N_vec[0])
    N_mat_sqrt[1,1] = np.sqrt(N_vec[1])
    
    J_est = np.matmul(N_mat_sqrt, s_inv)
    J_est = np.matmul(J_est, N_mat_sqrt)
    J_est = np.eye(2) - J_est
    
    if pd.pos_def(J_est) and pd.pos_def(np.eye(2) - J_est):
        regime = 'high'
        estimates = J_est
        
    else:
        regime = 'low'
    
    #low
    if regime == 'low':
        N_mat= np.zeros((2,2))
        N_mat[0,0] = N_vec[0]
        N_mat[1,1] = N_vec[1]
        N_mat_inv = np.linalg.inv(N_mat)
        min_est = np.matmul(N_mat_inv,s)
        min_est = np.matmul(min_est,N_mat_inv)
        estimates = min_est
    
    s1 = np.sum(sample[0:N1,:],0)
    s2 = np.sum(sample[N1:N1+N2,:],0)
    fisher_corr = pearson.fisher(s1, s2)
    
    
    
    return regime, estimates, fisher_corr
    
    