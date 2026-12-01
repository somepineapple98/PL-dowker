# PL Dowker

PL Dowker computes the filtration of the Dowker complex $\mathcal{D}(X,K)$ where $$X$$ is a finite point cloud and $$K$$ is a compact geometric simplicial complex.

The package provides a Rust library for computing these filtrations, as well as optional Python bindings using PyO3 and maturin. Code is still being optimise, and we welcome any suggested improvements.

Note: this has been tested and compiles for Windows and Mac. If using other operating systems, you may need manually change the `Cargo.toml` file dependency for `ndarray-linalg`. The relevant lines are
```toml
[target.'cfg(target_os = "macos")'.dependencies]
ndarray-linalg = { version = "0.18.1", default-features = false, features = ["openblas-system"] }

[target.'cfg(target_os = "windows")'.dependencies]
ndarray-linalg = { version = "0.18.1", default-features = false, features = ["intel-mkl-static"] }
```
where `target_os` and `features` may need to be changed.

## Installing in python

From the repository root, create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The prompt should now start with `(.venv)`.

With the virtual environment active, install maturin and numpy:

```powershell
python -m pip install maturin numpy
```

To compile and store PL Dowker, run maturin from the repository root:

```powershell
maturin develop --release
```

Important: If the Rust source changes, again run

```powershell
maturin develop --release
```

## Python usage

After installing PL Dowker in python, example code can be found in the `experiments` folder. You may need to install several common packages with `pip` to run some of these.
- In `showcase.py` there are several simple test functions
- In `accuracy-experiments.py` we compute Dowker PH for $$\mathcal{D}(X,[0,1]^d)$$ for $$X$$ a random point on $$[0,1]^d$$, and compute bottleneck and 1-Wasserstein distances between Dowker PH and PH of the alpha-complex filtration of $$X$$
- In `graph-points-experiments.py` we compute Dowker PH for $$\mathcal{D}(X,G)$$ where $$X$$ is a random point cloud and $$G$$ is a random geometric graph, and compare this to the computational time and accuracy of computing $$\mathcal{D}(X,Y)$$ for $$Y$$ a subsampling of $$G$$
- In `simplicial-points-experiments.py` we compute Dowker PH for $$\mathcal{D}(X,K)$$ where $$X$$ is a random point cloud and $$K$$ is a random geometric alpha-complex, and compare this to the computational time and accuracy of computing $$\mathcal{D}(X,Y)$$ for $$Y$$ a subsampling of $$K$$

All data generated from the latter three scripts in our own performance tests is stored in the `experiments\data` subfolder for reproducibility purposes.

The main function to be used from PL Dowker is `full_filtration`. This takes as input
- a list of 2D numpy arrays specifying the vertices of the (maximal) geometric simplices $$K$$
- a 2D numpy array specifying all points in $$X$$
- an integer specifying the maximum PH dimension to be calculated

and outputs the filtration of $$\mathcal{D}(X,K)$$ as a list of `(simplex,filtration_value)` tuples. This can be directly input into Gudhi or other TDA libraries to compute PH.
For example:
```python
import pl_dowker as pl
import numpy as np
import networkx as nx
import gudhi as gd
import random

## generate random point cloud and list of edges of random graph
n_point_cloud_vertices = 100
n_graph_vertices = 20
point_cloud = np.array([[random.random(),random.random()] for _ in range(n_point_cloud_vertices)])
pos = {ii : (random.gauss(0,1),random.gauss(0,1)) for ii in range(n_graph_vertices)}
random_graph = nx.random_geometric_graph(n_graph_vertices,1,pos=pos)
edges = [np.array([pos[v1],pos[v2]]) for v1,v2 in G.edges]

## compute Dowker filtration
max_PH_dim = 1
dowker_filtration = pl.full_filtration(edges,point_cloud,max_PH_dim)

## the filtration can now be fed into a Gudhi simplex tree
st = gd.SimplexTree()
for splx,filtration_value in dowker_filtration:
    st.insert(splx,filtration=filtration_value)

## and now we can compute PH
bc = st.persistence()
gd.plot_persistence_diagram(bc)
```

## Rust usage

PL Dowker was written with intent to bind to python, so functionality is low and we have not tested with existing Rust TDA libraries.

In `src/main.rs` we have a sample calculation for computing a filtration of $$\mathcal{D}(X,K)$$ in $$\mathbb{R}^4$$ where $$X$$ is three (predefined) random points and $$K$$ is the 2-skeleton of a 3-simplex. The main function we use is `full_filtration`, which takes in
- a vector of 2D arrays of maximal simplices of $$K$$ with data type `Vec<Array2<f64>>`
- a 2D array (in view format) of points with data type `ArrayView2<'_, f64>`
- a `usize` integer specifying the maximum PH dimension to be calculated

and outputs the filtaration of $$\mathcal{D}(X,K)$$ as a vector of `(simplex,filtration_value)` tuples with data type `Vec<(Vec<usize>, f64)>`

If point clouds or simplices are presented as arrays, slices or vectors, they will need to be converted to Arrays like what is done in `src/main.rs`.