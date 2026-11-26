#![allow(non_snake_case)]
use clarabel::algebra::*;
use clarabel::solver::*;
use combinations::Combinations;
use ndarray::{Array, Array1, Array2, ArrayView2, Axis, ArrayView1};
use ndarray_linalg::Inverse;
use ndarray_stats::QuantileExt;
use std::cmp;
use std::collections::HashMap;
use std::ops::{BitAnd, BitOr};

use std::collections::BTreeSet;

pub fn full_filtration(
    max_witness_simplices: Vec<Array2<f64>>,
    points: ArrayView2<'_, f64>,
    max_PH_dim: usize,
) -> Vec<(Vec<usize>, f64)> {
    //////
    ////// TODO: rewrite all of this so instead of (loop max-simplices of K) -> (loop Dowker simplices) -> (sweep cofaces)
    //////          we do (loop Dowker simplices) -> (loop max-simplices of K) -> sweep
    //////
    
    let n_points = points.nrows();

    let dk = max_witness_simplices[0].nrows();
    let splx = max_witness_simplices[0].view();
    let mut filtration: Vec<(Vec<usize>, f64)> = if dk>1 {full_filtration_from_simplex(splx,points,dk,n_points,max_PH_dim)} else {full_filtration_from_point(splx.row(0),points, n_points, max_PH_dim)};

    let num_simplices = filtration.len();
    for ii in 1..max_witness_simplices.len() {
        let splx = max_witness_simplices[ii].view();
        let dk = splx.nrows();
        let splx_filtration = if dk>1 {full_filtration_from_simplex(splx,points,dk,n_points,max_PH_dim)} else {full_filtration_from_point(splx.row(0), points, n_points, max_PH_dim)};
        for jj in 0..num_simplices {
            if splx_filtration[jj].1 < filtration[jj].1 {
                filtration[jj] = splx_filtration[jj].clone();
            }
        }
    }
    return filtration;
}

pub fn full_filtration_from_point(
    vtx: ArrayView1<f64>,
    points: ArrayView2<'_, f64>,
    n_points: usize,
    max_PH_dim: usize,
) -> Vec<(Vec<usize>, f64)> {
    let max_dim_iter = cmp::min(max_PH_dim + 2, n_points);
    let mut filtration: Vec<(Vec<usize>, f64)> = vec![];

    let mut distances = vec!();
    for row in points.rows() {
        let perp_array = &row-&vtx;
        let dist = perp_array.dot(&perp_array).sqrt();
        distances.push(dist);
    }
    // add simplices in ascending dimension
        for dn in 1..(max_dim_iter + 1) {

            // sort through all combinations of indices
            let index_list: Box<dyn Iterator<Item = Vec<usize>>> = if dn == n_points {
                Box::new(std::iter::once((0..n_points).collect()))
            } else {
                Box::new(Combinations::new((0..n_points).collect(), dn))
            };

              for indices in index_list { 
                let mut max_distance: f64 = distances[indices[0]];
                for ii in 1..indices.len() {
                    max_distance = max_distance.max(distances[indices[ii]]);
                }
                filtration.push((indices,max_distance))
            }
        }
    return filtration;
}

pub fn full_filtration_from_simplex(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
    dk: usize,
    n_points: usize,
    max_PH_dim: usize,
) -> Vec<(Vec<usize>, f64)> {
    let max_dim_iter = cmp::min(max_PH_dim + 2, n_points);
    //////
    ////// TODO: check at some point if saving filtration as hashmap is faster
    ////// TODO: better way to store simplices -- probably initiate simplex heap as vector of BTrees of n-simplices and _remove_ simplices if swept
    //////
    let mut filtration: Vec<(Vec<usize>, f64)> = vec![];
    let mut simplex_heap: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut found_duplicate: bool = false;

    // add simplices in ascending dimension
    for dn in 1..(max_dim_iter + 1) {

        // sort through all combinations of indices
        let index_list: Box<dyn Iterator<Item = Vec<usize>>> = if dn == n_points {
            Box::new(std::iter::once((0..n_points).collect()))
        } else {
            Box::new(Combinations::new((0..n_points).collect(), dn))
        };

        for indices in index_list {
            // check if simplex has been added already
            if !simplex_heap.contains(&indices) {
                // if new to filtration, save filtration value and simplex
                let new_points = points.select(Axis(0), &indices);
                let (witness, distance) =
                    simplex_to_points_filtration_bypass_lower_dims(splx, new_points.view(),dk);
                filtration.push((indices.clone(), distance));
                simplex_heap.insert(indices.clone());

                if dn<max_dim_iter {
                    // while here, we scan all indices which are already witnessed by the same witness point
                    let witness_array = Array::from_vec(witness);
                    let dist_sq = distance*distance;
                    let mut covered_points: Vec<usize> = vec![];
                    for (jj, other_point) in points.rows().into_iter().enumerate() {
                        match indices.binary_search(&jj) {
                            Ok(_) => { }
                            Err(_) => {
                                // if our witness already observes another point, add it to the list
                                let perp_array = witness_array.clone() - other_point.clone();
                                if (perp_array).dot(&perp_array) <= dist_sq {
                                    covered_points.push(jj);
                                    
                                    let mut sigma = indices.clone();
                                    sigma.push(jj);
                                    sigma.sort();
                                    filtration.push((sigma.clone(), distance));
                                    if !simplex_heap.insert(sigma.clone()) {
                                        found_duplicate = true;
                                    }
                                }
                            }
                        }
                    }
                    
                    if dn < max_dim_iter-1 {
                        let num_covered = covered_points.len();
                        let max_iter_ii = cmp::min(num_covered, max_dim_iter - dn);
                        // now we add all cofaces which are observed by this witness point to our filtration
                        for nn in 2..(max_iter_ii + 1) {
                            let new_index_list: Box<dyn Iterator<Item = Vec<usize>>> = if nn == num_covered
                            {
                                Box::new(std::iter::once(covered_points.clone()))
                            } else {
                                Box::new(Combinations::new(covered_points.clone(), nn))
                            };
                            for mut sigma in new_index_list {
                                sigma.append(&mut indices.clone());
                                sigma.sort();

                                filtration.push((sigma.clone(), distance));
                                simplex_heap.insert(sigma.clone());
                            }
                        }
                    }
                }
            }
        }

    }
    // check that we haven't added a simplex multiple times (eg from equidistant points)
    if found_duplicate {
        let mut duplicate_hash = HashMap::new();
        for (sigma, distance) in filtration {
            duplicate_hash.entry(sigma)
                .and_modify(|old_dist: &mut f64| *old_dist = old_dist.min(distance))
                .or_insert(distance);
        }
        filtration = duplicate_hash.into_iter().collect();
    }   
    filtration.sort_by(|(x1, _f1), (x2, _f2)| x1.partial_cmp(x2).unwrap());
    return filtration;
}

pub fn simplex_to_points_filtration_bypass_lower_dims(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
    dk: usize,
) -> (Vec<f64>, f64) {
    let dn = points.nrows();

    // if only creating a vertex, we know what to do regardless of splx
    if dn == 1 {
        return simplex_to_vertex_filtration(splx, points.row(0).to_vec(), dk);
    }

    // if splx is an edge, we only need to look at pairwise cases
    if dk == 2 {
        let x0 = splx.row(0);
        let dX = &splx.row(1) - &x0;
        let mut Y = vec!();
        let mut dXY = vec!();
        for row in points.rows() {
            Y.push(row.clone());
            dXY.push(&row - &x0);
        }

        for ii in 0..(dn-1) {
            for jj in (ii+1)..dn {
                let dY = &Y[jj] - &Y[ii];

                let norm_xyii_sq = dXY[ii].dot(&dXY[ii]);
                let norm_xyjj_sq = dXY[jj].dot(&dXY[jj]);
                let num = norm_xyjj_sq - norm_xyii_sq;
                let denom = 2. * dY.dot(&dX);
                let coeff = num / denom;

                let meet_point = &x0 + coeff * &dX;
                let perp_array = &Y[ii] - &meet_point;
                let dist_sq = (perp_array).dot(&perp_array);

                if dn==2 {
                    return (meet_point.to_vec(), dist_sq.sqrt());
                } else {
                    let mut terminate_here= true;
                    for kk in 0..dn {
                        if (kk != ii).bitor(kk != jj) {
                            let perp_kk = &Y[kk] - &meet_point;
                            let dist_sq_kk = (perp_kk).dot(&perp_kk);
                            if dist_sq_kk > dist_sq {
                                terminate_here = false;
                                break;
                            }
                        }
                    }
                    if terminate_here {
                        return (meet_point.to_vec(), dist_sq.sqrt());
                    }
                }
            }
        }
    }


    // failing this, it is hard to avoid programming the solution
        //////
        ////// TODO: if dn=dk then this should just be the intersection of planes with the simplex (like for edges)
        //////
    alt_clarabel_filtration_value(splx, points, dn, dk, false)
}

pub fn simplex_to_points_filtration(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
    if_clarabel_is_verbose: bool,
) -> (Vec<f64>, f64) {
    let dk: usize = splx.nrows();
    let dn: usize = points.nrows();

    // if only creating a vertex, we know what to do regardless of splx
    if dn == 1 {
        return simplex_to_vertex_filtration(splx, points.row(0).to_vec(), dk);
    }

    // if splx is just a node, we only need to calculate the max distance
    if dk == 1 {
        let meet_point = &splx.row(0);
        let mut dist_sq: f64 = 0.0;
        for x_ii in points.rows() {
            let perp_array = meet_point - &x_ii;
            let dist_ii_sq = (perp_array).dot(&perp_array);
            dist_sq = dist_sq.max(dist_ii_sq);
        }
        return (meet_point.to_vec(), dist_sq.sqrt());
    }

    // if splx is an edge, we only need to look at pairwise cases
    if dk == 2 {
        let X = splx.clone();
        let dX = &X.row(1) - &X.row(0);
        let norm_squared: f64 = dX.dot(&dX);

        // check if the edge is merged at the same time as any of their points
        let mut norm_dYii_sq = vec![];
        let mut indices_to_check = vec![];
        for ii in 0..dn {
            let dY = &points.row(ii) - &X.row(0);
            let dYdotdX = dY.dot(&dX);
            let mut coeff = dYdotdX / norm_squared;
            coeff = if coeff > 0.0 { coeff.min(1.0) } else { 0.0 };
            let projected_point = &X.row(0) + coeff * &dX;
            let perp_array = &points.row(ii) - &projected_point;
            let dist_sq = (perp_array).dot(&perp_array);
            let mut indices_to_check_ii = vec![];
            for jj in 0..dn {
                if ii != jj {
                    let perp_ii_jj = &points.row(jj) - &projected_point;
                    let dist_sq_ii_jj = (perp_ii_jj).dot(&perp_ii_jj);
                    if dist_sq_ii_jj > dist_sq {
                        indices_to_check_ii.push(jj);
                    }
                }
            }
            if indices_to_check_ii.len() == 0 {
                return (projected_point.to_vec(), dist_sq.sqrt());
            }
            norm_dYii_sq.push(dY.dot(&dY));
            indices_to_check.push(indices_to_check_ii.clone());
        }

        // now we test all pairs of points which form an edge later than their boundary vertices
        for ii in 0..dn {
            for jj in &indices_to_check[ii] {
                if (*jj > ii).bitand(indices_to_check[*jj].contains(&ii)) {
                    let dY = &points.row(*jj) - &points.row(ii);
                    let denom = 2. * dY.dot(&dX);
                    let num = norm_dYii_sq[*jj] - norm_dYii_sq[ii];
                    let mut coeff = num / denom;
                    coeff = if coeff > 0.0 { coeff.min(1.0) } else { 0.0 };
                    let projected_point = &X.row(0) + coeff * &dX;
                    let perp_array = &points.row(ii) - &projected_point;
                    let dist_sq = (perp_array).dot(&perp_array);
                    let mut terminate_here = true;
                    for kk in 0..dn {
                        if (kk != ii).bitor(kk != *jj) {
                            let perp_kk = &points.row(kk) - &projected_point;
                            let dist_sq_kk = (perp_kk).dot(&perp_kk);
                            if dist_sq_kk > dist_sq {
                                terminate_here = false;
                                break;
                            }
                        }
                    }
                    if terminate_here {
                        return (projected_point.to_vec(), dist_sq.sqrt());
                    }
                }
            }
        }
    }

    // failing this, we can't avoid programming the solution
    // currently just using the SOCP, but possibly faster to reduce to several QP's
    let dim: usize = splx.ncols();
    clarabel_filtration_value(splx, points, dn, dk, dim, if_clarabel_is_verbose)
}

pub fn edge_to_vertex_filtration(
    splx: ArrayView2<'_, f64>,
    point: Vec<f64>,
    indices: [usize; 2],
) -> (Vec<f64>, f64) {
    // call this function if you have simplified your simplex_to_vertex_filtration to a case where the simplex or facet is an edge
    let point_array = Array::from_vec(point);
    let x0 = splx.row(indices[0]);

    let dX = &splx.row(indices[1]) - &x0;
    let dY = &point_array - &x0;

    let norm_squared = dX.dot(&dX);
    let dYdotdX = dY.dot(&dX);
    let mut coeff = dYdotdX / norm_squared;
    coeff = if coeff > 0.0 { coeff.min(1.0) } else { 0.0 };

    let meet_point_array = &x0 + coeff * dX;
    let perp_array = point_array - meet_point_array.clone();
    let dist = (perp_array).dot(&perp_array).sqrt();
    (meet_point_array.to_vec(), dist)
}

pub fn clarabel_filtration_value(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
    dn: usize,
    dk: usize,
    dim: usize,
    is_verbose: bool,
) -> (Vec<f64>, f64) {
    // SOCP has input y = [d lambda^T]^T where d is max distance and lambda are simplex coordinates
    // goal is to minimise d^2 - need to write this as 1/2 * y^T.P.y + q^T.y
    let mut colptr: Vec<usize> = vec![0, 1];
    for _ in 0..dk {
        colptr.push(1);
    }
    let P: CscMatrix = CscMatrix::new(dk + 1, dk + 1, colptr, vec![0], vec![1.0]);
    let mut q: Vec<f64> = vec![0.0];
    for _ in 0..dk {
        q.push(0.0)
    }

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
    let splx_transposed: ndarray::prelude::ArrayBase<
        ndarray::ViewRepr<&f64>,
        ndarray::prelude::Dim<[usize; 2]>,
        f64,
    > = splx.t();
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
    // (dim+1)(n+1) second order cones (one cone for each point x_i for all dim coordinates + a distance coordinate)
    let mut cones: Vec<SupportedConeT<f64>> = vec![ZeroConeT(1), NonnegativeConeT(dk + 1)];
    for _ in 0..dn {
        cones.push(SecondOrderConeT(dim + 1));
    }

    // can now plug into clarabel and solve
    let settings = DefaultSettingsBuilder::default()
        .verbose(is_verbose)
        .max_iter(2000)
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

    println!("--- second solver took {:?} iterations and returned {:?}",solver.solution.iterations,solver.solution.status);

    (meet_point, dist)
}

pub fn alt_clarabel_filtration_value(
    splx: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
    dn: usize,
    dk: usize,
    is_verbose: bool,
) -> (Vec<f64>, f64) {
    let splx_transposed = splx.t();
    let x0 = points.row(0);
    let half_norm_x0_sq = 0.5*x0.dot(&x0);

    // create P
    let P_array = splx.dot(&splx_transposed);
    let mut rows: Vec<Vec<f64>> = vec!();
    for row in P_array.rows() {
        rows.push(row.to_vec());
    }
    let P = CscMatrix::from(rows.as_slice());

    // create q
    let q = (-1.0 * splx.dot(&x0)).to_vec();

    // add simplex restrictions
    let mut A: CscMatrix = CscMatrix::identity(dk); // coordinates are non-negative
    A.negate();
    let Acoord: CscMatrix = CscMatrix::from(&[Array1::ones(dk).to_vec()]); // coordinates sum to 1
    A = CscMatrix::vcat(&A, &Acoord).unwrap();
    let mut b: Vec<f64> = Array1::zeros(dk).to_vec();
    b.push(1.0);

    // add restriction that all distances are equal
    for ii in 1..dn {
        let xii = points.row(ii);
        let dx = &xii - &x0;
        let newA = CscMatrix::from(&[dx.dot(&splx_transposed).to_vec()]);
        A = CscMatrix::vcat(&A, &newA).unwrap();
        b.push(0.5*xii.dot(&xii) - half_norm_x0_sq);
    }

    // add cones describing restrictions
    let cones: Vec<SupportedConeT<f64>> = vec![NonnegativeConeT(dk), ZeroConeT(dn)];

    // can now plug into clarabel and solve
    let settings = DefaultSettingsBuilder::default()
        .verbose(is_verbose)
        .max_step_fraction(0.98)
        .build()
        .unwrap();
    let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
    solver.solve();

    // otherwise check no numerical errors occured and the solver worked
    if solver.solution.status==SolverStatus::Solved {
        // break up solution into distance (first term) and simplex coordinates (remaining terms)
        if solver.solution.iterations > 50 {println!("Took {:?} iterations",solver.solution.iterations);}
        let coords = Array1::from_vec(solver.solution.x);
        let meet_point_array = coords.dot(&splx);
        let perp_array = &meet_point_array - &x0;

        return (meet_point_array.to_vec(),perp_array.dot(&perp_array).sqrt());
    } else {
        // if a numerical error in the solution, revert to original SOCP formula
        println!("Solution error on {:?}-simplex: {:?}",dn-1,solver.solution.status);
        println!("--- objective difference {:?}",(solver.solution.obj_val - solver.solution.obj_val_dual).abs());
        return clarabel_filtration_value(splx, points, dn, dk, splx.ncols(), is_verbose)
    }

    
}

pub fn simplex_to_vertex_filtration(
    splx: ArrayView2<'_, f64>,
    point: Vec<f64>,
    dk: usize,
) -> (Vec<f64>, f64) {
    let point_array = Array::from_vec(point.clone());

    if dk == 1 {
        // save the (single) vertex and the distance to the vertex
        let meet_point = splx.clone().row(0).to_vec();
        let meet_point_array = Array::from_vec(meet_point.clone());
        let perp_array = meet_point_array - point_array;
        let dist = (perp_array).dot(&perp_array).sqrt();
        return (meet_point, dist);
    }

    if dk == 2 {
        // project onto line segment between two boundary vertices
        // save the projected point and the max to this projected point
        let indices: [usize; 2] = [0, 1];
        return edge_to_vertex_filtration(splx, point, indices);
    }

    // otherwise we proceed by induction on dimension, testing if facets of splx are the closest point
    let v0 = splx.row(0);
    let mut vix = vec![&point_array - &v0];
    let mut v0j = vec![Array1::zeros(splx.ncols())];
    let mut v0x_dot_v0k = vec![0.0];
    for jj in 1..dk {
        v0j.push(&splx.row(jj) - &v0);
        v0x_dot_v0k.push(v0j[jj].dot(&vix[0]));
    }
    let mut vij = vec![v0j.clone()];
    let v0x_dot_vjk = vec![v0x_dot_v0k.clone()];
    let mut vix_dot_vjk = vec![v0x_dot_vjk];

    // check if the first vertex of splx is the closest point
    if *v0x_dot_v0k.iter().max_by(|a, b| a.total_cmp(b)).unwrap() <= 0.0 {
        return (v0.to_vec(), vix[0].dot(&vix[0]).sqrt());
    }

    // now we check for all the other vertices of splx
    for ii in 1..dk {
        let vii = splx.row(ii);
        vix.push(&point_array - &vii);
        let mut viix_dot_v0k = vec![];
        for jj in 0..dk {
            viix_dot_v0k.push(v0j[jj].dot(&vix[ii]));
        }
        let viix_dot_vjk = vec![viix_dot_v0k.clone()];
        vix_dot_vjk.push(viix_dot_vjk.clone());
        let viix_dot_v0ii = viix_dot_v0k[ii];

        // check if vertex ii is the closest point
        if (viix_dot_v0ii >= 0.0)
            .bitand(*viix_dot_v0k.iter().max_by(|a, b| a.total_cmp(b)).unwrap() <= viix_dot_v0ii)
        {
            return (vii.to_vec(), vix[ii].dot(&vix[ii]).sqrt());
        }
    }

    // now we check if edges are the closest
    for ii in 1..dk {
        // is projection onto [v0,vii] in between v0 and vii?
        if (vix_dot_vjk[0][0][ii] >= 0.0).bitand(vix_dot_vjk[ii][0][ii] <= 0.0) {
            let mut passes_test = true;
            for jj in 0..dk {
                if jj != ii {
                    if &vix_dot_vjk[0][0][jj] * &vij[0][ii].dot(&vij[0][ii]) > &vix_dot_vjk[0][0][ii] * &vij[0][ii].dot(&vij[0][jj]) {
                        passes_test = false;
                        break;
                    }
                }
            }
            if passes_test {
                let indices: [usize; 2] = [0, ii];
                return edge_to_vertex_filtration(splx, point, indices);
            }
        }
    }

    // now we check all other edges
    for ii in 1..dk {
        let vii = splx.row(ii);
        vij.push(vec![]);
        let mut vix_dot_vijj = vec![];
        for jj in 0..dk {
            vij[ii].push(&splx.row(jj) - &vii);
            vix_dot_vijj.push(vij[ii][jj].dot(&vix[ii]));
            if jj + 1 < ii {
                vix_dot_vjk[ii].push(vec![]);
            }
        }
        vix_dot_vjk[ii].push(vix_dot_vijj.clone());

        for jj in ii + 1..dk {
            // is projection onto [vii,vjj] in between vii and vjj?
            if (vix_dot_vjk[ii][0][jj] >= vix_dot_vjk[ii][0][ii])
                .bitand(vix_dot_vjk[jj][0][ii] >= vix_dot_vjk[jj][0][jj])
            {
                let mut passes_test = true;
                for kk in 0..dk {
                    if (kk != ii).bitand(kk != jj) {
                        if &vix_dot_vjk[ii][ii][kk] * &vij[ii][jj].dot(&vij[ii][jj]) > &vix_dot_vjk[ii][ii][jj] * &vij[ii][kk].dot(&vij[ii][jj]) {
                            passes_test = false;
                            break;
                        }
                    }
                }
                if passes_test {
                    let indices: [usize; 2] = [ii, jj];
                    return edge_to_vertex_filtration(splx, point, indices);
                }
            }
        }
    }

    // now we check higher dimensional simplices
    let mut vij_dot_vik = vec![];
    let dim: usize = splx.ncols();
    for ll in 3..dk {
        // the dimension of each facet
        for indices in Combinations::new((0..dk).collect(), ll) {
            let ii = indices[0];
            let remaining_indices = indices[1..ll].to_vec();

            if vij_dot_vik.len() == ii {
                let mut viij_dot_viik: Array2<f64> = Array2::zeros((dk, dk));
                for jj in 0..dk {
                    for kk in 0..dk {
                        if kk >= jj {
                            viij_dot_viik[[jj, kk]] = vij[ii][kk].dot(&vij[ii][jj]);
                        } else {
                            viij_dot_viik[[jj, kk]] = viij_dot_viik[[kk, jj]];
                        }
                    }
                }
                vij_dot_vik.push(viij_dot_viik.clone());
            }

            let inner_matrix = vij_dot_vik[ii]
                .select(Axis(0), &remaining_indices)
                .select(Axis(1), &remaining_indices)
                .inv()
                .unwrap();
            let right_matrix: Array1<f64> =
                Array1::from_vec(vix_dot_vjk[ii][ii].clone()).select(Axis(0), &remaining_indices);
            let coords = inner_matrix.dot(&right_matrix);
            // does projection land in the facet?

            if (coords.sum() <= 1.0).bitand(*coords.min().unwrap() >= 0.0) {
                let mut left_matrix: Array2<f64> = Array2::zeros((dim, ll - 1));
                for jj in 0..dim {
                    for (kk, idx) in remaining_indices.clone().into_iter().enumerate() {
                        left_matrix[[jj, kk]] = vij[ii][idx][jj];
                    }
                }
                let perp_array = &vix[ii] - &left_matrix.dot(&coords);
                let mut passes_test = true;
                for kk in 0..dk {
                    if !remaining_indices.contains(&kk) {
                        if vij[ii][kk].dot(&perp_array) > 0.0 {
                            passes_test = false;
                            break
                        }
                    }
                }
                if passes_test {
                    let meet_point_array = &point_array - &perp_array;
                    let dist = (perp_array).dot(&perp_array).sqrt();
                    return (meet_point_array.to_vec(), dist);
                }
            }
        }
    }

    // if we reach the full simplex, we just need to project onto the same hyperplane
    let remaining_indices: Vec<usize> = (1..dk).collect();
    if dk == 3 {
        // some cleanup if vij_dot_vik is empty because splx is a 2-simplex
        let mut v0j_dot_v0k: Array2<f64> = Array2::zeros((dk, dk));
        for jj in 0..dk {
            for kk in 0..dk {
                if kk >= jj {
                    v0j_dot_v0k[[jj, kk]] = vij[0][kk].dot(&vij[0][jj]);
                } else {
                    v0j_dot_v0k[[jj, kk]] = v0j_dot_v0k[[kk, jj]];
                }
            }
        }
        vij_dot_vik.push(v0j_dot_v0k.clone());
    }
    let inner_matrix = vij_dot_vik[0]
        .select(Axis(0), &remaining_indices)
        .select(Axis(1), &remaining_indices)
        .inv()
        .unwrap();
    let right_matrix: Array1<f64> =
        Array1::from_vec(vix_dot_vjk[0][0].clone()).select(Axis(0), &remaining_indices);
    let mut left_matrix: Array2<f64> = Array2::zeros((dim, dk - 1));
    for jj in 0..dim {
        for (kk, idx) in remaining_indices.clone().into_iter().enumerate() {
            left_matrix[[jj, kk]] = vij[0][idx][jj];
        }
    }
    let mut meet_point_array = left_matrix.dot(&inner_matrix).dot(&right_matrix);
    meet_point_array = meet_point_array + v0;
    let meet_point = meet_point_array.clone().to_vec();
    let perp_array = &meet_point_array - &point_array;
    let dist = (perp_array).dot(&perp_array).sqrt();
    return (meet_point, dist);
}
