mod filtrations;
use filtrations::clarabel_filtration_value;
use ndarray::Array2;

fn main() {
    let sigma = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]; // vertices of simplicial complex
    let points = [[0.83, 0.34, 0.47], [0.55, 0.05, 0.08]]; // points being observed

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
        clarabel_filtration_value(sigma.view(), points.view(),false)
    )
}

