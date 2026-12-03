# -*- coding: utf-8 -*-

import numpy as np
import pos_def as pd
from single_est import estimate
from scipy.optimize import minimize
from scipy.stats import norm as normal


N_vec=100*np.ones((2,),dtype=np.int64)
N_mat_sqrt= np.zeros((2,2))
N_mat_sqrt[0,0] = np.sqrt(N_vec[0])
N_mat_sqrt[1,1] = np.sqrt(N_vec[1])
N1 = N_vec[0]
N2 = N_vec[1]
N = np.sum(N_vec)
alpha = np.zeros((2,))
for i in range(2):
    alpha[i] = N_vec[i] / N

sample_size = 20
iterations = 100

J = np.zeros((2,2))
J[0,0] = 2
J[0,1] = .05
J[1,1] = 1.8
J[1,0] = J[0,1]
print('J is positive definite? ' + str(pd.pos_def(J)))
print(f'J is in the {pd.regime(J)} regime')

#Calculate minimum (m_1, m_2) of F given J
def F(variables):
    var_vect = np.array(variables)
    ret_val = 0.5*var_vect @ np.linalg.inv(J) @ var_vect
    for i in range(2):
        ret_val -= alpha[i] * np.log(np.cosh(var_vect[i] / np.sqrt(alpha[i])))
    return ret_val

m = minimize(F,[2,-2],method='Nelder-Mead', tol=10**-15).x
concentration_point = np.tanh(1/np.sqrt(alpha) * m)**2

orders_mag = 4
number_tol_levels = 3*orders_mag
tol = np.zeros(number_tol_levels+1)
highest_tol = 0.1
for i in range(0,orders_mag):
    for j in range(3):
        tol[3*i+j] = highest_tol**(i+1) / 2**j
tol[number_tol_levels] = -1

def norm_mat(A,B):
    dist = 0
    for i in range(2):
        for j in range(2):
            if np.abs(A[i,j] - B[i,j]) > dist:
                dist = np.abs(A[i,j] - B[i,j])
    return dist

def norm_vec(x,y):
    dist = 0
    for i in range(2):
        if np.abs(x[i] - y[i]) > dist:
            dist = np.abs(x[i] - y[i])
            
    return dist

# Fisher hypothesis test for independent groups using variables s1 and s2 from the sample
alpha_err = 0.05

correct_regime_count = 0
reject_indep_count = 0
within_count = np.zeros(number_tol_levels,dtype=int)

for iteration in range(iterations):
    regime, est, fisher_corr = estimate(J, N_vec, sample_size)
   
    print("iteration " + str(iteration+1))
   
    # #Use if J is high temp
    # if regime == 'high':
    #     # print('Regime correctly identified')
    #     J_est = est
    #     # print('J_est = ' + str(J_est))
    #     correct_regime_count += 1
    
    #     norm1 = norm_mat(J,J_est)
    #     # print('||J - J_est|| = ' + str(norm1))
    #     first_level_failed = next((level for level in range(number_tol_levels+1) if norm1 > tol[level]))   
    #     if first_level_failed == 0:
    #         print(f'outside tol {tol[0]}')
    #     else:
    #         for i in range(0,first_level_failed):
    #             within_count[i] += 1
            
    #         print('within tol ' + str(tol[first_level_failed-1]))
    
    #Use if J is low temp
    if regime == 'low':
        # print('Regime correctly identified')
        min_sqr = est
        # print('min_sqr = ' + str(min_sqr))
        correct_regime_count += 1   

        # print('concentration_point = ' + str(concentration_point))
        # print('min_est = ' + str(min_sqr))
        norm2 = norm_vec(concentration_point,[min_sqr[0,0],min_sqr[1,1]])
        # print('||concentration_point - min_est|| = ' + str(norm2))

        first_level_failed = next((level for level in range(number_tol_levels+1) if norm2 > tol[level]))
        
        if first_level_failed == 0:
            print(f'outside tol {tol[0]}')
        else:
            for i in range(0,first_level_failed):
                within_count[i] += 1
            
            print('within tol ' + str(tol[first_level_failed-1]))
    
    
    p_val = normal.cdf(-np.abs(fisher_corr),scale=1/np.sqrt(sample_size-3)) * 2
    if p_val < alpha_err:
        reject_indep_count += 1
        print('Indepent group h_0 rejected with p value ' + str(p_val))
    else:
        print('Indepent group h_0 not rejected with p value ' + str(p_val))
        


regime_percentage = correct_regime_count * 100.0 / iterations        
print(f'Regime correctly identified {regime_percentage}% of the time')

null_hyp_rejection_percentage = reject_indep_count * 100.0 / iterations
print(f'Indepent group h_0 rejected with alpha = {alpha_err} {null_hyp_rejection_percentage}% of the time')

within_percentage = within_count * 100.0 / iterations      
for i in range(number_tol_levels):
    print(f'Within tol {tol[i]} {within_percentage[i]}% of the time')
    
    
