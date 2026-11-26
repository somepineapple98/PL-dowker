#![allow(non_snake_case)]
use pl_dowker::full_filtration;

use combinations::Combinations;
use ndarray::Array2;
use ndarray::Axis;

fn main() {
    // a 3-simplex in R^4
    let sigma = [
        [0., 0., 0., 0.],
        [1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 1., 1.],
    ];

    // a small point cloud in R^4
    let points = [
        [0.83, 0.34, 0.47, 0.27],
        [0.55, 0.05, 0.08, 0.33],
        [0.34, 0.81, 0.57, 0.76],
    ]; // points being observed
    let max_PH_dim: usize = 2;

    // convert the simplex and point cloud into Array2 data types
    let sigma = Array2::from_shape_vec(
        (sigma.len(), sigma[0].len()),
        sigma.into_iter().flatten().collect(),
    )
    .unwrap();

    let points = Array2::from_shape_vec(
        (points.len(), points[0].len()),
        points.into_iter().flatten().collect(),
    )
    .unwrap();

    // take the 2-skeleton of the 3-simplex
    let mut max_simplices = vec![];
    for indices in Combinations::new((0..sigma.nrows()).collect(), 3) {
        let max_splx = sigma.select(Axis(0), &indices).clone();
        max_simplices.push(max_splx);
    }
    
    // compute the full filtration
    println!(
        "{:?}",
        full_filtration(max_simplices, points.view(), max_PH_dim)
    );
}
