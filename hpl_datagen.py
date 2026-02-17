import numpy as np
import futhark_data

def generate_system(n):
    """
    Generate a random dense matrix A and vector b for the system Ax = b.
    
    Args:
        n (int): Size of the matrix A (n x n) and vector b (n).
        
    Returns:
        A (numpy.ndarray): Random dense matrix of size n x n.
        b (numpy.ndarray): Random vector of size n.
    """
    # Generate random invertible matrix A
    A = np.random.rand(n, n) + n * np.eye(n)
    
    # Generate random vector b
    b = np.random.rand(n)
    
    return A, b

def main():
    sizes = [10, 100, 1000, 10000, 20000]
    for size in sizes:
        filename = f"data/dense_{size}x{size}.in"
        print(f"Generating {filename}")
        with open(filename, "+wb") as f:
            A, b = generate_system(size)
            futhark_data.dump(A, f, binary=True)
            futhark_data.dump(b, f, binary=True)
        print(f"Solving {filename}...")
        solution = np.linalg.solve(A, b)
        filename = f"data/dense_{size}x{size}_solution.in"
        print(f"Writing solution {filename}")
        with open(filename, "+wb") as f:
            futhark_data.dump(solution, f, binary=True)
        
if __name__ == "__main__":
    main()