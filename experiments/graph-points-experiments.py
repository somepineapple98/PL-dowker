import pl_dowker as pl
from random import random, gauss
import numpy as np
import networkx as nx
import gudhi as gd
from gudhi.wasserstein import wasserstein_distance
from matplotlib import pyplot as plt
from time import time
from tqdm import tqdm
import polars as pol
import os

n_point_cloud = 100
n_graph_vertices = 50
graph_rad = 1.5
epsilon_values = [0.3]*100 + [0.4]*100 + [0.5]*100
d = 3
max_PH_dim = d-1

num_trials = len(epsilon_values)

"""
Compare computation speed and accuracy of PH(Dowker(X,K)) and PH(Dowker(X,Y))
    -- X is a point cloud of n points in R^d
    -- K is a random graph in R^d
    -- Y is an epsilon-dense sample of K
"""

num_edges = []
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

for epsilon in tqdm(epsilon_values):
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

    if len(graph_edges)==0:
        print('no edges short enough')
        ii_min,jj_min,d_min = 0,0,np.inf
        for ii,v_ii in enumerate(original_vertices):
            for jj in range(ii+1,n_graph_vertices):
                v_jj = original_vertices[jj]
                d_ii_jj = np.linalg.norm(v_ii-v_jj)
                if d_ii_jj<d_min:
                    ii_min,jj_min,d_min = ii,jj,d_ii_jj
        add_vertices = add_vertices.union({ii_min,jj_min})
        graph_edges.append(np.array([original_vertices[ii_min],original_vertices[jj_min]]))

    num_edges.append(len(graph_edges))

    if plot_things:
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
    t0_PL = time()

    dowker_filtration = pl.full_filtration(graph_edges,point_cloud,max_PH_dim)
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

    t1_sample = time()

    bc_sampled = st_sampled.persistence()

    t2_sample = time()
    sampling_dowker_filtration_time.append(t1_sample-t0_sample)
    sampling_dowker_ph_time.append(t2_sample-t1_sample)

    ### calculate and return bottleneck distance
    bd_dist,wass_dist = dist_function(bc_pl,bc_sampled)
    bottleneck_distances.append(bd_dist)
    wasserstein_distances.append(wass_dist)
    wasserstein_norms.append(norm_function(bc_pl))

    if plot_things:
        plt.figure()
        gd.plot_persistence_barcode(bc_pl)
        plt.show()
        plt.close()

        plt.figure()
        gd.plot_persistence_barcode(bc_sampled)
        plt.show()
        plt.close()


new_data = [pol.Series("Dimension", [d] * num_trials, dtype=pol.Int64),
            pol.Series("Number of points", [n_point_cloud] * num_trials, dtype=pol.Int64),
            pol.Series("Number of edges", num_edges, dtype=pol.Int64),
            pol.Series("Min edge length", [graph_rad] * num_trials, dtype=pol.Float64),
            pol.Series("Edge coverage", [epsilon/2 for epsilon in epsilon_values], dtype=pol.Float64),
            pol.Series("PL Dowker filtration compute time", pl_dowker_filtration_time, dtype=pol.Float64),
            pol.Series("PL Dowker PH compute time", pl_dowker_ph_time, dtype=pol.Float64),
            pol.Series("PL Dowker PH 1-Wasserstein norm", wasserstein_norms, dtype=pol.Float64),
            pol.Series("Subsampled Dowker filtration compute time", sampling_dowker_filtration_time, dtype=pol.Float64),
            pol.Series("Subsampled Dowker PH compute time", sampling_dowker_ph_time, dtype=pol.Float64),
            pol.Series("Max PH dimension", [max_PH_dim] * num_trials, dtype=pol.Int64),
            pol.Series("Bottleneck distance between PH", bottleneck_distances, dtype=pol.Float64),
            pol.Series("1-Wasserstein distance between PH", wasserstein_distances, dtype=pol.Float64)]

file_path = os.path.dirname(os.path.realpath(__file__)) + "/data/"
file_name = file_path + "graph-points.csv"
temp_file_name = file_path + "graph-points.temp.csv"

old_lf = pol.scan_csv(file_name)
new_lf = pol.concat([old_lf,pol.LazyFrame(new_data)])

new_lf.sink_csv(temp_file_name)
os.replace(temp_file_name,file_name)