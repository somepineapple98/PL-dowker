import pl_dowker as pl
from random import random, gauss
import numpy as np
import networkx as nx
import gudhi as gd
from matplotlib import pyplot as plt

n_point_cloud = 20
n_graph_vertices = 10
graph_rad = 1.5
epsilon = 0.5
d = 2
max_PH_dim = 1

"""
Compare computation speed and accuracy of PH(Dowker(X,K)) and PH(Dowker(X,Y))
    -- X is a point cloud of n points in R^d
    -- K is a random graph in R^d
    -- Y is an epsilon-dense sample of K

To do:
    -- allow different distributions for X and K
    -- compute time
    -- better algorithm for computing PH for sampled points
"""

### generate point cloud and random graph
point_cloud = np.array([[5*random()-2.5 for _ in range(d)] for _ in range(n_point_cloud)],dtype=np.float64)
original_vertices = [np.array([gauss(0, 2) for _ in range(d)]) for _ in range(n_graph_vertices)]
graph_edges = []
add_vertices = set()
for ii,v_ii in enumerate(original_vertices):
    for jj in range(ii+1,n_graph_vertices):
        v_jj = original_vertices[jj]
        if np.linalg.norm(v_ii-v_jj)<graph_rad:
            add_vertices = add_vertices.union({ii,jj})
            graph_edges.append(np.array([v_ii,v_jj]))


pos = {ii : tuple(vtx) for ii,vtx in enumerate(original_vertices)}
G = nx.random_geometric_graph(n_graph_vertices, graph_rad, pos=pos)
for node in list(nx.isolates(G)):
    G.remove_node(node)
plt.figure()
nx.draw(G,pos=pos)
plt.scatter(*tuple(zip(*point_cloud)),c='r')
plt.show()
plt.close()

### calculate PL-Dowker PH
dowker_filtration = pl.full_filtration(graph_edges,point_cloud,max_PH_dim)
st_pl = gd.SimplexTree()
for splx,filtration_value in dowker_filtration:
    st_pl.insert(splx,filtration=filtration_value)
bc_pl = st_pl.persistence()

### densely sample graph and computer resulting Dowker PH
sampled_vertices = [np.array([original_vertices[ii]]) for ii in add_vertices]
for edge in graph_edges:
    v0,v1 = edge[0],edge[1]
    length = np.linalg.norm(v1-v0)
    n_plus_one = int(np.ceil(length/epsilon))
    for ii in range(1,n_plus_one):
        sampled_vertices.append(np.array([(1-ii/n_plus_one)*v0 + (ii/n_plus_one)*v1]))

sampled_filtration = pl.full_filtration(sampled_vertices,point_cloud,max_PH_dim)
st_sampled = gd.SimplexTree()
for splx,filtration_value in sampled_filtration:
    st_sampled.insert(splx,filtration=filtration_value)
bc_sampled = st_sampled.persistence()


### calculate and return bottleneck distance
def d_bottleneck(bc_1,bc_2,dims=list(range(max_PH_dim+1))):
    bars_1 = [list(bar) for dim,bar in bc_1 if dim in dims]
    bars_2 = [list(bar) for dim,bar in bc_2 if dim in dims]
    return gd.bottleneck_distance(bars_1,bars_2)

print(bc_pl)

print(bc_sampled)

print(d_bottleneck(bc_pl,bc_sampled))