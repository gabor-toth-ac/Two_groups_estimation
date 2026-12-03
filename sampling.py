# -*- coding: utf-8 -*-


import numpy as np

rng = np.random.default_rng()

# generate sample where each new observation is generated from a separate initial configuration
def generate_sample(J, N_vec, N, sample_size, interval):
    # report_interval = np.max([1,np.ceil(10**7/(N*sample_size))])
    sample = np.zeros((N,sample_size))
    
    for samp in range(sample_size):
        curr = np.array(rng.choice([-1,1], size=N),dtype=np.int64)
        
        for k in range(interval):
            pos = rng.integers(0,high=N,dtype=np.int32)
            future = np.copy(curr)
            future[pos] = -curr[pos]
            
            u = rng.uniform()
            # ratio = prob(J, N_vec, future) / prob(J, N_vec, curr)
            # if ratio >= u:
            #     curr = future
            
            diff = exp_diff(J, N_vec, future, curr)
            if diff >= 0:
                curr = future
            elif np.exp(diff) >= u:
                curr = future
                
        # print(voting_margins(N_vec, curr))
        sample[:,samp] = curr
        
        # if (samp%report_interval == 0):
        #     print(str(samp/sample_size * 100) + '%')

    
    return sample


# generate_sample where each new observation is generated from the last one by taking some number of steps
# def generate_sample(J, N_vec, N, sample_size, interval):
#     essays = interval * sample_size
#     # print(str(essays) + ' total steps')
#     sample = np.zeros((N,sample_size))
#     initial = np.array(rng.choice([-1,1], size=N),dtype=np.int64)
#     curr = np.copy(initial)
    
#     for n in range(1,essays+1):
#         pos = rng.integers(0,high=N,dtype=np.int32)
#         future = np.copy(curr)
#         future[pos] = -curr[pos]
        
#         u = rng.uniform()
#         # ratio = prob(J, N_vec, future) / prob(J, N_vec, curr)
#         # if ratio >= u:
#         #     curr = future
        
#         diff = exp_diff(J, N_vec, future, curr)
#         if diff >= 0:
#             curr = future
#         elif np.exp(diff) >= u:
#             curr = future
        
#         if n%interval == 0:
#             sample[:,n//interval-1] = curr
            
#         if n%report_interval == 0:
#             print(str(float(n)/essays*100) + '%')
    
#     return sample

def exp_diff(J, N_vec, x, y):
    M = N_vec.size
    s1 = voting_margins(N_vec, x)
    s2 = voting_margins(N_vec, y)
    aux1 = 0.
    aux2 = 0.
    for lam in range(M):
        for mu in range(M):
            aux1 += s1[lam]*s1[mu] * J[lam,mu] / np.sqrt(N_vec[lam]*N_vec[mu])
            aux2 += s2[lam]*s2[mu] * J[lam,mu] / np.sqrt(N_vec[lam]*N_vec[mu])
            
    return (aux1 - aux2)/2
    

def prob(J, N_vec, x):
    M = N_vec.size
    s = voting_margins(N_vec, x)
    aux = 0.
    for lam in range(M):
        for mu in range(M):
            aux += s[lam]*s[mu] * J[lam,mu] / np.sqrt(N_vec[lam]*N_vec[mu])
            
    aux /= 2
    aux = np.exp(aux)
    return aux

def voting_margins(N_vec, x):
    M = N_vec.size
    s = np.zeros((M,),dtype=np.int64)
    last = 0
    for lam in range(M):
        first = last
        last += N_vec[lam]
        group_conf = x[first:last]
        s[lam] = np.sum(group_conf)
        
    return s


# def config(x):
#     if (x==conf1).all():
#         counter[0] += 1
#     elif (x==conf2).all():
#         counter[1] += 1
#     elif (x==conf3).all():
#         counter[2] += 1
#     elif (x==conf4).all():
#         counter[3] += 1


# conf1 = np.ones((N,),dtype=np.int8)
# conf2 = np.ones((N,),dtype=np.int8)
# conf2[1]=-1
# conf3 = np.ones((N,),dtype=np.int8)
# conf3[0]=-1
# conf4 = -np.ones((N,),dtype=np.int8)
# counter = np.zeros((4,),dtype=np.int32)
# p1 = prob(conf1)
# p2 = prob(conf2)
# p3 = prob(conf3)
# p4 = prob(conf4)
# Z = p1+p2+p3+p4
# p1 /= Z
# p2 /= Z
# p3 /= Z
# p4 /= Z
