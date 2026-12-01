import pl_dowker as pl
from random import random
import numpy as np
from itertools import product
from scipy.spatial import Delaunay
import gudhi as gd
from tqdm import tqdm
import os
import polars as pol
from gudhi.hera import wasserstein_distance

n = 100
d_values = [2]*1000
max_PH_dim_values = [d-1 for d in d_values]

num_trials = len(d_values)

"""
Compare PH(Dowker(X,K)) with PH(Cech(X)): the bottleneck distance should be bounded by Clarabel accuracy
    -- X is a point cloud of n points on [0,1]^d
    -- K is a triangulation of [0,1]^d

To do:
    -- allow different distributions for X
"""

bottlenecks = []
wassersteins = []


### note: need to square dowker filtration values to compare with alpha
def transport_distance(bc_dowker,bc_alpha,dims,function="wasserstein-1"):
        bars_dowker, bars_alpha = [], []
        for dim in dims:
            bars_dowker.append([list(bar) for dd,bar in bc_dowker if dd==dim])
            bars_alpha.append([[np.sqrt(b),np.sqrt(d)] for dd,(b,d) in bc_alpha if dd==dim])
        if function=="bottleneck":
            return max([gd.bottleneck_distance(bars_dowker[ii],bars_alpha[ii]) for ii in range(len(dims))])
        elif "wasserstein" in function:
            wasserstein_p = float(function.split("-")[1])
            return sum([wasserstein_distance(bars_dowker[ii],bars_alpha[ii],internal_p=wasserstein_p)**wasserstein_p for ii in range(len(dims))])**(1/wasserstein_p)

for d,max_PH_dim in tqdm(list(zip(d_values,max_PH_dim_values))):
    ### generate point cloud and unit hypercube triangulation
    point_cloud = np.array([[random() for _ in range(d)] for _ in range(n)],dtype=np.float64)
    hypercube_vertices = np.array(list(product([0, 1], repeat=d)),dtype=np.float64)
    simplicial_complex = [splx for splx in hypercube_vertices[Delaunay(hypercube_vertices).simplices]]

    ### calculate dowker PH
    dowker_filtration = pl.full_filtration(simplicial_complex,point_cloud,max_PH_dim)
    st_dowker = gd.SimplexTree()
    for splx,filtration_value in dowker_filtration:
        st_dowker.insert(splx,filtration=filtration_value)
    bc_dowker = st_dowker.persistence()

    ### calculate alpha complex PH
    alpha_complex = gd.AlphaComplex(points=point_cloud)
    st_alpha = alpha_complex.create_simplex_tree()
    bc_alpha = st_alpha.persistence()

    ### calculate distances
    bottlenecks.append(transport_distance(bc_dowker,bc_alpha,range(max_PH_dim+1),function="bottleneck"))
    wassersteins.append(transport_distance(bc_dowker,bc_alpha,range(max_PH_dim+1),function="wasserstein-1"))


bottlenecks = np.array(bottlenecks)
wassersteins = np.array(wassersteins)

print(f"Across {num_trials} simulations:")
print(f"-- Bottleneck distances: median = {np.median(bottlenecks)}, range = [{bottlenecks.min(),bottlenecks.max()}]")
print(f"-- Wasserstein-1 distances: median = {np.median(wassersteins)}, range = [{wassersteins.min(),wassersteins.max()}]")

new_data = [pol.Series("Dimension", d_values, dtype=pol.Int64),
            pol.Series("Number of points", [n] * num_trials, dtype=pol.Int64),
            pol.Series("Max PH dimension", max_PH_dim_values, dtype=pol.Int64),
            pol.Series("Bottleneck distances", bottlenecks, dtype=pol.Float64),
            pol.Series("1-Wasserstein distances", wassersteins, dtype=pol.Float64)]

file_path = os.path.dirname(os.path.realpath(__file__)) + "/data/"
file_name = file_path + "cech-comparison.csv"
temp_file_name = file_path + "cech-comparison.temp.csv"

old_lf = pol.scan_csv(file_name)
new_lf = pol.concat([old_lf,pol.LazyFrame(new_data)])

new_lf.sink_csv(temp_file_name)
os.replace(temp_file_name,file_name)