import pl_dowker as pl
from random import random
from scipy.stats import qmc
import numpy as np
import gudhi as gd
from gudhi.wasserstein import wasserstein_distance
from time import time
from tqdm import tqdm
from math import factorial
import polars as pol
import os

n_point_cloud = 100
n_alpha_vertices = 20
alpha = 0.75
epsilon_values = [0.15]*100 + [0.175]*100 #+ [0.2]*100 #[0.025]*100 + [0.05]*100 + [0.075]*100 + [0.1]*100 + [0.15]*100 + [0.2]*100
d = 3
max_PH_dim = 1

num_trials = len(epsilon_values)

"""
Compare computation speed and accuracy of PH(Dowker(X,K)) and PH(Dowker(X,Y))
    -- X is a point cloud of n points in R^d
    -- K is a random alpha complex in R^d
    -- Y is an approximate epsilon-dense sample of K
"""

num_simplices = []
pl_dowker_filtration_time = []
pl_dowker_ph_time = []
sampling_dowker_filtration_time = []
sampling_dowker_ph_time = []
bottleneck_distances = []
wasserstein_distances = []
wasserstein_norms = []
plot_things = False

def dist_function(bc_1,bc_2,dims=list(range(max_PH_dim+1))):
    bars_1, bars_2 = [], []
    for dim in dims:
        bars_1.append([list(bar) for dd,bar in bc_1 if dd==dim])
        bars_2.append([list(bar) for dd,bar in bc_2 if dd==dim])
    return max([gd.bottleneck_distance(bars_1[ii],bars_2[ii]) for ii in range(len(dims))]), float(sum([wasserstein_distance(np.array(bars_1[ii]),np.array(bars_2[ii]),internal_p=1) for ii in range(len(dims))]))

def norm_function(bc,dims=list(range(max_PH_dim+1))):
    bars = []
    for dim in dims:
        if dim==0:
            bars.append(sorted([list(bar) for dd,bar in bc if dd==dim],key=lambda x: (x[1],-x[0]))[:-1])
        else:
            bars.append([list(bar) for dd,bar in bc if dd==dim])

    return float(sum([wasserstein_distance(np.array(bars[ii]),np.empty([1,2]),internal_p=1) for ii in range(len(dims))]))

def simplicialsample(TT,d,ep):
    transformed_points = []
    volume = abs(np.linalg.det([row - TT[0] for row in TT[1:]]))/factorial(d)
    N_points = int(np.ceil(volume/ep**d))
    sampler = qmc.Sobol(d=d)
    sample = sampler.random_base2(m=int(np.ceil(np.log2(N_points))))
    for point in sample:
        if d==2:
            s,r = np.sqrt(point[0]),point[1]
            transformed_points.append(TT.T@np.array([1-s,(1-r)*s,r*s]))
        elif d==3:
            q,s,r = np.cbrt(point[0]),np.sqrt(point[1]),point[2]
            transformed_points.append(TT.T@np.array([1-q,(1-r)*q,(1-s)*q*r,q*r*s]))
        else:
            raise ValueError("Only built to support d=2 or d=3 at the moment")

    return np.array(transformed_points)

for epsilon in tqdm(epsilon_values):
    ### generate point cloud and random graph
    point_cloud = np.array([[2*random() for _ in range(d)] for _ in range(n_point_cloud)],dtype=np.float64)

    original_vertices = np.array([[2*random() for _ in range(d)] for _ in range(n_alpha_vertices)])
    st = gd.AlphaComplex(original_vertices).create_simplex_tree()
    alpha_simplices = [original_vertices[indices] for indices,filtration_value in st.get_filtration() if (filtration_value<alpha**d) and (len(indices)==d+1)]
    if len(alpha_simplices)==0:
        print(f"no {d}-simplices small enough")
        ind_min,f_min = [],np.inf
        for indices,filtration_value in st.get_filtration():
            if (len(indices)==d+1) and filtration_value<f_min:
                ind_min,f_min = indices,filtration_value
        alpha_simplices = [original_vertices[ind_min,:]]

    num_simplices.append(len(alpha_simplices))

    ### calculate PL-Dowker PH
    t0_PL = time()

    dowker_filtration = pl.full_filtration(alpha_simplices,point_cloud,max_PH_dim)
    st_pl = gd.SimplexTree()
    for splx,filtration_value in dowker_filtration:
        st_pl.insert(splx,filtration=filtration_value)

    t1_PL = time()

    bc_pl = st_pl.persistence()

    t2_PL = time()
    pl_dowker_filtration_time.append(t1_PL-t0_PL)
    pl_dowker_ph_time.append(t2_PL-t1_PL)

    ### densely sample graph and computer resulting Dowker PH
    t0_sample = time()

    sampled_vertices = np.concatenate([simplicialsample(TT,d,epsilon) for TT in alpha_simplices] + [np.unique(np.concatenate([TT for TT in alpha_simplices]),axis=0)])
    sampled_vertices = [np.array([point]) for point in sampled_vertices]
    sampled_filtration = pl.full_filtration(sampled_vertices,point_cloud,max_PH_dim)
    st_sampled = gd.SimplexTree()
    for splx,filtration_value in sampled_filtration:
        st_sampled.insert(splx,filtration=filtration_value)

    t1_sample = time()

    bc_sampled = st_sampled.persistence()

    t2_sample = time()

    if plot_things:
        from matplotlib import pyplot as plt
        plt.figure()
        for TT in alpha_simplices:
            pt = plt.Polygon(TT,**{'color':'#4A90E2'})
            plt.gca().add_patch(pt)
        plt.scatter(np.concatenate(sampled_vertices)[:,0],np.concatenate(sampled_vertices)[:,1],c='#D0021B',s=3)
        plt.scatter(point_cloud[:,0],point_cloud[:,1],c='k',marker='*',s=5)
        plt.title(r"$\epsilon={}$".format(epsilon))
        plt.show()
        plt.close()


    sampling_dowker_filtration_time.append(t1_sample-t0_sample)
    sampling_dowker_ph_time.append(t2_sample-t1_sample)

    ### calculate and return bottleneck distance
    bd_dist,wass_dist = dist_function(bc_pl,bc_sampled)
    bottleneck_distances.append(bd_dist)
    wasserstein_distances.append(wass_dist)
    wasserstein_norms.append(norm_function(bc_pl))


new_data = [pol.Series("Dimension", [d] * num_trials, dtype=pol.Int64),
            pol.Series("Number of points", [n_point_cloud] * num_trials, dtype=pol.Int64),
            pol.Series("Number of maximal simplices", num_simplices, dtype=pol.Int64),
            pol.Series("alpha", [alpha] * num_trials, dtype=pol.Float64),
            pol.Series("Simplex approximate coverage", [epsilon/2 for epsilon in epsilon_values], dtype=pol.Float64),
            pol.Series("PL Dowker filtration compute time", pl_dowker_filtration_time, dtype=pol.Float64),
            pol.Series("PL Dowker PH compute time", pl_dowker_ph_time, dtype=pol.Float64),
            pol.Series("PL Dowker PH 1-Wasserstein norm", wasserstein_norms, dtype=pol.Float64),
            pol.Series("Subsampled Dowker filtration compute time", sampling_dowker_filtration_time, dtype=pol.Float64),
            pol.Series("Subsampled Dowker PH compute time", sampling_dowker_ph_time, dtype=pol.Float64),
            pol.Series("Max PH dimension", [max_PH_dim] * num_trials, dtype=pol.Int64),
            pol.Series("Bottleneck distance between PH", bottleneck_distances, dtype=pol.Float64),
            pol.Series("1-Wasserstein distance between PH", wasserstein_distances, dtype=pol.Float64)]

file_path = os.path.dirname(os.path.realpath(__file__)) + "/data/"
file_name = file_path + "simplicial-points.csv"
temp_file_name = file_path + "simplicial-points.temp.csv"

old_lf = pol.scan_csv(file_name)
new_lf = pol.concat([old_lf,pol.LazyFrame(new_data)])

new_lf.sink_csv(temp_file_name)
os.replace(temp_file_name,file_name)