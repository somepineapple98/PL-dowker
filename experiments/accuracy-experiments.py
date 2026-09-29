import pl_dowker as pl
from random import random
import numpy as np
from itertools import product
from scipy.spatial import Delaunay
import gudhi as gd

n = 100
d = 3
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
def d_bottleneck(bc_dowker,bc_alpha,dims=list(range(max_PH_dim+1))):
    bars_dowker = [[b**2,d**2] for dim,(b,d) in bc_dowker if dim in dims]
    bars_alpha = [list(bar) for dim,bar in bc_alpha if dim in dims]
    return gd.bottleneck_distance(bars_dowker,bars_alpha)

print(d_bottleneck(bc_dowker,bc_alpha))