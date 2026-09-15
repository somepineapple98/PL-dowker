#![allow(non_snake_case)]
mod filtrations;
use filtrations::simplex_to_points_filtration;
use ndarray::Array2;

fn main() {
    let sigma = [[0., 0., 0., 0.], [1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]];
    let points = [[0.83, 0.34, 0.47, 0.27], [0.55, 0.05, 0.08, 0.33], [0.34, 0.81, 0.57, 0.76]]; // points being observed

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


    println!(
        "{:?}",
        simplex_to_points_filtration(sigma.view(), points.view(), false)
    );
}

