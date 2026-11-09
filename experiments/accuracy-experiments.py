import pl_dowker as pl
from random import random
import numpy as np
from itertools import product
from scipy.spatial import Delaunay
import gudhi as gd
from gudhi.hera import wasserstein_distance

n = 100
d = 2
max_PH_dim = d-1

"""
Compare PH(Dowker(X,K)) with PH(Cech(X)): the bottleneck distance should be bounded by Clarabel accuracy
    -- X is a point cloud of n points on [0,1]^d
    -- K is a triangulation of [0,1]^d

To do:
    -- allow different distributions for X
"""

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

### calculate and return bottleneck distance
### note: need to square dowker filtration values to compare with alpha
def transport_distance(bc_dowker,bc_alpha,dims=list(range(max_PH_dim+1)),function="wasserstein-1"):
    bars_dowker, bars_alpha = [], []
    for dim in dims:
        bars_dowker.append([list(bar) for dd,bar in bc_dowker if dd==dim])
        bars_alpha.append([[np.sqrt(b),np.sqrt(d)] for dd,(b,d) in bc_alpha if dd==dim])
    if function=="bottleneck":
        return max([gd.bottleneck_distance(bars_dowker[ii],bars_alpha[ii]) for ii in range(len(dims))])
    elif "wasserstein" in function:
        wasserstein_p = float(function.split("-")[1])
        return sum([wasserstein_distance(bars_dowker[ii],bars_alpha[ii],internal_p=wasserstein_p)**wasserstein_p for ii in range(len(dims))])**(1/wasserstein_p)


print(transport_distance(bc_dowker,bc_alpha,function="bottleneck"))
print(transport_distance(bc_dowker,bc_alpha,function="wasserstein-1"))
print(transport_distance(bc_dowker,bc_alpha,function="wasserstein-2"))