"""Small end-to-end showcase of all six PL-dowker Python functions."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

import pl_dowker


FloatArray = npt.NDArray[np.float64]
Filtration = list[tuple[list[int], float]]


def print_result(name: str, result: object) -> None:
    """Print a result under an easily scanned heading."""
    print(f"\n{name}\n{'-' * len(name)}")
    print(result)


def check_witness_result(
    result: tuple[FloatArray, float], ambient_dimension: int
) -> None:
    """Check the common ``(witness, distance)`` return interface."""
    witness, distance = result
    assert isinstance(witness, np.ndarray)
    assert witness.dtype == np.float64
    assert witness.shape == (ambient_dimension,)
    assert np.all(np.isfinite(witness))
    assert isinstance(distance, float)
    assert np.isfinite(distance)
    assert distance >= 0.0


def check_filtration(filtration: Filtration) -> None:
    """Check the common filtration return interface."""
    assert isinstance(filtration, list)
    assert filtration
    for simplex, value in filtration:
        assert isinstance(simplex, list)
        assert all(isinstance(index, int) for index in simplex)
        assert isinstance(value, float)
        assert np.isfinite(value)
        assert value >= 0.0


def main() -> None:
    # Rows of splx are the vertices of the witness simplex. Rows of points are
    # the points being observed. Both arrays use the same ambient dimension.
    splx: FloatArray = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float64,
    )
    points: FloatArray = np.array(
        [
            [0.25, 1.0],
            [0.75, 1.0],
        ],
        dtype=np.float64,
    )
    point: FloatArray = points[0].copy()
    ambient_dimension = splx.shape[1]

    # 1. Construct a filtration from one maximal witness simplex.
    from_simplex: Filtration = pl_dowker.full_filtration_from_simplex(
        splx,
        points,
        max_PH_dim=1,
    )
    check_filtration(from_simplex)
    print_result("full_filtration_from_simplex", from_simplex)

    # 2. Construct a filtration from a list of maximal witness simplices.
    full: Filtration = pl_dowker.full_filtration(
        [splx],
        points,
        max_PH_dim=1,
    )
    check_filtration(full)
    assert full == from_simplex
    print_result("full_filtration", full)

    # 3. Find the witness point in splx that minimizes the maximum distance to
    # all rows of points.
    points_result = pl_dowker.simplex_to_points_filtration(splx, points)
    check_witness_result(points_result, ambient_dimension)
    print_result("simplex_to_points_filtration", points_result)

    # 4. Project one point onto the simplex.
    vertex_result = pl_dowker.simplex_to_vertex_filtration(splx, point)
    check_witness_result(vertex_result, ambient_dimension)
    print_result("simplex_to_vertex_filtration", vertex_result)

    # 5. Project one point onto the edge selected by two simplex row indices.
    edge_result = pl_dowker.edge_to_vertex_filtration(splx, point, [0, 1])
    check_witness_result(edge_result, ambient_dimension)
    print_result("edge_to_vertex_filtration", edge_result)

    # 6. Call the Clarabel-based optimizer directly. The wrapper infers all
    # dimension arguments from the arrays.
    clarabel_result = pl_dowker.clarabel_filtration_value(
        splx,
        points,
        is_verbose=False,
    )
    check_witness_result(clarabel_result, ambient_dimension)
    print_result("clarabel_filtration_value", clarabel_result)

    tested_functions: Sequence[str] = (
        "full_filtration_from_simplex",
        "full_filtration",
        "simplex_to_points_filtration",
        "simplex_to_vertex_filtration",
        "edge_to_vertex_filtration",
        "clarabel_filtration_value",
    )
    print(f"\nAll {len(tested_functions)} Python interfaces passed their checks.")


if __name__ == "__main__":
    main()
