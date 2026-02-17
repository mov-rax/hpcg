-- HPL equivalent in futhark
--
-- ==
-- tags { futhark-opencl futhark-c }
--
-- compiled input @ data/dense_10x10.in
-- output @ data/dense_10x10_solution.in
-- compiled input @ data/dense_100x100.in
-- compiled input @ data/dense_1000x1000.in
-- compiled input @ data/dense_10000x10000.in


import "lib/github.com/diku-dk/linalg/lu"

module lu = mk_lu f64

entry main [n] (A: [n][n]f64) (b: [n]f64): [n]f64 =
    lu.ols 16 A b