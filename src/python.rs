use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::filtrations;

fn validate_pair(
    splx: &ndarray::ArrayView2<'_, f64>,
    points: &ndarray::ArrayView2<'_, f64>,
) -> PyResult<()> {
    if splx.nrows() == 0 {
        return Err(PyValueError::new_err("splx must contain at least one row"));
    }
    if points.nrows() == 0 {
        return Err(PyValueError::new_err(
            "points must contain at least one row",
        ));
    }
    if splx.ncols() != points.ncols() {
        return Err(PyValueError::new_err(format!(
            "splx and points must have the same number of columns (got {} and {})",
            splx.ncols(),
            points.ncols()
        )));
    }
    Ok(())
}

fn resolve_max_dim(max_PH_dim: Option<usize>, n_points: usize) -> usize {
    max_PH_dim.unwrap_or_else(|| n_points.saturating_sub(1))
}

#[pyfunction(signature = (splx, points, max_PH_dim=None))]
fn full_filtration_from_simplex(
    splx: PyReadonlyArray2<'_, f64>,
    points: PyReadonlyArray2<'_, f64>,
    max_PH_dim: Option<usize>,
) -> PyResult<Vec<(Vec<usize>, f64)>> {
    let splx = splx.as_array();
    let points = points.as_array();
    validate_pair(&splx, &points)?;
    Ok(filtrations::full_filtration_from_simplex(
        splx,
        points,
        splx.nrows(),
        points.nrows(),
        resolve_max_dim(max_PH_dim, points.nrows()),
    ))
}

#[pyfunction(signature = (max_witness_simplices, points, max_PH_dim=None))]
fn full_filtration(
    max_witness_simplices: Vec<PyReadonlyArray2<'_, f64>>,
    points: PyReadonlyArray2<'_, f64>,
    max_PH_dim: Option<usize>,
) -> PyResult<Vec<(Vec<usize>, f64)>> {
    if max_witness_simplices.is_empty() {
        return Err(PyValueError::new_err(
            "max_witness_simplices must contain at least one array",
        ));
    }
    let points_view = points.as_array();
    let mut simplices = Vec::with_capacity(max_witness_simplices.len());
    for (index, simplex) in max_witness_simplices.iter().enumerate() {
        let simplex_view = simplex.as_array();
        validate_pair(&simplex_view, &points_view).map_err(|error| {
            PyValueError::new_err(format!("invalid max_witness_simplices[{index}]: {error}"))
        })?;
        simplices.push(simplex_view.to_owned());
    }
    Ok(filtrations::full_filtration(
        simplices,
        points_view,
        resolve_max_dim(max_PH_dim, points_view.nrows()),
    ))
}

#[pyfunction(signature = (splx, points, if_clarabel_is_verbose=false))]
fn simplex_to_points_filtration<'py>(
    py: Python<'py>,
    splx: PyReadonlyArray2<'_, f64>,
    points: PyReadonlyArray2<'_, f64>,
    if_clarabel_is_verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let splx = splx.as_array();
    let points = points.as_array();
    validate_pair(&splx, &points)?;
    let (witness, distance) =
        filtrations::simplex_to_points_filtration(splx, points, if_clarabel_is_verbose);
    Ok((witness.into_pyarray(py), distance))
}

#[pyfunction]
fn edge_to_vertex_filtration<'py>(
    py: Python<'py>,
    splx: PyReadonlyArray2<'_, f64>,
    point: PyReadonlyArray1<'_, f64>,
    indices: [usize; 2],
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let splx = splx.as_array();
    let point = point.as_array();
    if splx.nrows() == 0 || splx.ncols() != point.len() {
        return Err(PyValueError::new_err(
            "splx must be non-empty and have the same coordinate dimension as point",
        ));
    }
    if indices[0] >= splx.nrows() || indices[1] >= splx.nrows() {
        return Err(PyValueError::new_err("indices are out of bounds for splx"));
    }
    let (witness, distance) = filtrations::edge_to_vertex_filtration(splx, point.to_vec(), indices);
    Ok((witness.into_pyarray(py), distance))
}

#[pyfunction(signature = (splx, points, is_verbose=false))]
fn clarabel_filtration_value<'py>(
    py: Python<'py>,
    splx: PyReadonlyArray2<'_, f64>,
    points: PyReadonlyArray2<'_, f64>,
    is_verbose: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let splx = splx.as_array();
    let points = points.as_array();
    validate_pair(&splx, &points)?;
    let (witness, distance) = filtrations::clarabel_filtration_value(
        splx,
        points,
        points.nrows(),
        splx.nrows(),
        splx.ncols(),
        is_verbose,
    );
    Ok((witness.into_pyarray(py), distance))
}

#[pyfunction]
fn simplex_to_vertex_filtration<'py>(
    py: Python<'py>,
    splx: PyReadonlyArray2<'_, f64>,
    point: PyReadonlyArray1<'_, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let splx = splx.as_array();
    let point = point.as_array();
    if splx.nrows() == 0 || splx.ncols() != point.len() {
        return Err(PyValueError::new_err(
            "splx must be non-empty and have the same coordinate dimension as point",
        ));
    }
    let (witness, distance) =
        filtrations::simplex_to_vertex_filtration(splx, point.to_vec(), splx.nrows());
    Ok((witness.into_pyarray(py), distance))
}

#[pymodule]
fn pl_dowker(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(full_filtration_from_simplex, module)?)?;
    module.add_function(wrap_pyfunction!(full_filtration, module)?)?;
    module.add_function(wrap_pyfunction!(simplex_to_points_filtration, module)?)?;
    module.add_function(wrap_pyfunction!(edge_to_vertex_filtration, module)?)?;
    module.add_function(wrap_pyfunction!(clarabel_filtration_value, module)?)?;
    module.add_function(wrap_pyfunction!(simplex_to_vertex_filtration, module)?)?;
    Ok(())
}
