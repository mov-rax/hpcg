import numpy as np
import subprocess
import futhark_data
import pathlib

def numpy_to_futhark_text(arr: np.ndarray, futhark_dtype: str) -> str:
    """Convert NumPy array to Futhark text dataset format."""
    shape_str = "".join(f"[{d}]" for d in arr.shape)
    values_str = " ".join(map(str, arr.flatten()))
    return f"{futhark_dtype}{shape_str} {values_str}\n"

def generate_hpcg_input(n, density, tol, max_iter, output_prefix):
    # Generate sparse matrix in CSR format
    matrix = np.random.rand(n, n)
    mask = np.random.rand(n, n) < density
    matrix = matrix * mask
    np.fill_diagonal(matrix, np.abs(np.diag(matrix)) + 1.0)  # Ensure diagonal dominance
    
    values = matrix[np.nonzero(matrix)]
    col_indices = np.nonzero(matrix)[1].astype(np.int64)
    row_offsets = np.zeros(n+1, dtype=np.int64)
    
    offset = 0
    for i in range(n):
        row_offsets[i] = offset
        offset += np.count_nonzero(matrix[i])
    row_offsets[n] = offset
    
    # Generate vectors
    diag = np.diag(matrix)
    rhs = np.random.rand(n)
    x0 = np.zeros(n)
    
    # Save in Futhark's binary format
    datums = [
        (values, "values"),
        (col_indices, "col_indices"),
        (row_offsets, "row_offsets"),
        (diag, "diag"),
        (rhs, "rhs"),
        (x0, "x0")
    ]
    with open(f"{output_prefix}.in", "+wb") as f:
        for (data, _) in datums:
            futhark_data.dump(data, f, binary=True)
        futhark_data.dump(np.float64(tol), f, binary=True)
        futhark_data.dump(np.int32(max_iter), f, binary=True)

    
    # with open(f"{output_prefix}.in", "rb") as f:
    #     oof = futhark_data.load(f)
    #     for omega in oof:
    #         print(omega)


def generate_data():
    # Problem sizes (adjust density based on size)
    sizes = {
        "small": (100, 0.1, 1e-5, 1000),
        "medium": (1000, 0.01, 1e-5, 1000),
        "large": (5000, 0.001, 1e-5, 1000),
        "realistic": (10000, 0.0005, 1e-6, 5000)
    }
    
    output_dir = "data/"
    for prefix, (n, density, tol, max_iter) in sizes.items():
        print(f"Generating {prefix} problem (n={n}, density={density})")
        generate_hpcg_input(n, density, tol, max_iter, f"{output_dir}/{prefix}")

if __name__ == "__main__":
    generate_data()
