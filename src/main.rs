#![allow(non_snake_case)]
use clarabel::algebra::*;
use clarabel::solver::*;
use ndarray::Array;
use ndarray::Array2;
use ndarray::ArrayView2;

fn zeros(n: usize) -> Vec<f64> {
    vec![0.; n as usize]
}

fn clarabel_filtration_value(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
) -> (Vec<f64>, f64) {
    let dk: usize = splx.nrows();
    let dn: usize = points.nrows();

    // SOCP has input y = [d lambda^T]^T where d is max distance and lambda are simplex coordinates
    // goal is to minimise d^2 - need to write this as 1/2 * y^T.P.y + q^T.y
    let mut colptr: Vec<usize> = vec![0, 1];
    for _ in 0..dk {
        colptr.push(1);
    }
    let P: CscMatrix = CscMatrix::new(dk + 1, dk + 1, colptr, vec![0], vec![1.0]);
    let q: Vec<f64> = zeros(dk + 1);

    // add the restriction that simplex coordinates sum to 1: [0 1 ... 1].y = 1
    let mut row: Vec<f64> = vec![0.0];
    for _ in 0..dk {
        row.push(1.0);
    }
    let mut A: CscMatrix = CscMatrix::from(&[row]);
    let mut b: Vec<f64> = vec![1.0];

    // add the restriction that all distances and coordinates are non-negative: -Id.y <= 0
    let mut Anonneg: CscMatrix = CscMatrix::identity(dk + 1);
    Anonneg.negate();
    A = CscMatrix::vcat(&A, &Anonneg).unwrap();

    for _ in 0..(dk + 1) {
        b.push(0.0);
    }

    // add second order cone restrictions: ||sigma.lambda - x_i||<=d for each point x_i
    // for clarabel, need: [0 x_i^T]^T - block([[-1]],sigma).y is in the standard second order cone
    let splx_transposed: ndarray::prelude::ArrayBase<ndarray::ViewRepr<&f64>, ndarray::prelude::Dim<[usize; 2]>, f64> = splx.t();
    let Acone: CscMatrix = CscMatrix::from(splx.columns());
    let Acone: CscMatrix = CscMatrix::blockdiag(&[&CscMatrix::from(&[[-1.]]), &Acone]).unwrap();

    for point in points.rows() {
        A = CscMatrix::vcat(&A, &Acone).unwrap();

        b.push(0.0);

        for coordinate in point {
            b.push(*coordinate);
        }
    }

    // cones describing restrictions: 1 zero cone (sum of coordinates equals 1),
    // k+2 nonnegative cones (distance and coordinates non-negative),
    // (k+1)(n+1) second order cones (one cone for each point x_i for all (k+1) coordinates of lambda)
    let mut cones: Vec<SupportedConeT<f64>> = vec![ZeroConeT(1), NonnegativeConeT(dk + 1)];
    
    for _ in 0..dn {
        cones.push(SecondOrderConeT(dk));
    }

    // can now plug into clarabel and solve
    let settings = DefaultSettingsBuilder::default()
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();

    // break up solution into distance (first term) and simplex coordinates (remaining terms)
    let mut coords: Vec<f64> = Vec::with_capacity(dk);

    for i in 1..solver.solution.x.len() {
        coords.push(solver.solution.x[i]);
    }

    let dist = solver.solution.x[0];

    let coords = Array::from_vec(coords);
    let meet_point_array = splx_transposed.dot(&coords);
    let meet_point = meet_point_array.to_vec();

    (meet_point, dist)
}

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
        clarabel_filtration_value(sigma.view(), points.view())
    )
}

