-- High Performance Conjugate Gradients (HPCG) benchmark implementation
-- Reference: https://www.hpcg-benchmark.org/
--
-- ==
-- tags { futhark-opencl futhark-c }
--
-- compiled input @ data/small.in
-- compiled input @ data/medium.in
-- compiled input @ data/large.in
-- compiled input @ data/realistic.in

-- Helper function: dot product
let dotprod [n] (a: [n]f64) (b: [n]f64) : f64 =
  reduce (+) 0.0 (map2 (*) a b)
  -- f64.sum (map2 (*) a b)

-- Sparse matrix-vector multiplication (CSR format)
let csr_matvec [n] [m] (values: [m]f64) (col_indices: [m]i64)
                        (row_offsets: [n+1]i64) (vec: [n]f64) : [n]f64 =
  map (\i ->
         let start = row_offsets[i]
         let end_idx = row_offsets[i+1]
         let num_elems = end_idx - start
         in if num_elems == 0 then 0.0
         else 
             let cols = col_indices[start:end_idx] :> [num_elems]i64
             let vals = values[start:end_idx] :> [num_elems]f64
             in f64.sum (map (\j -> vals[j] * vec[cols[j]]) (iota num_elems)))
      (iota n)

-- PCG solver with Jacobi preconditioner
entry main [n] [m] (values: [m]f64) (col_indices: [m]i64)
                   (row_offsets: [n+1]i64) (diag: [n]f64)
                   (rhs: [n]f64) (x0: [n]f64) (tol: f64) (max_iter: i32)
                   : ([n]f64, i32) =
  -- Initial residual calculation
  let r0 = map2 (-) rhs (csr_matvec values col_indices row_offsets x0)
  -- Apply preconditioner
  let z0 = map2 (/) r0 diag
  let rz0 = dotprod r0 z0
  -- Initial search direction and residual norm
  let p0 = z0
  let initial_residual = f64.sqrt (dotprod r0 r0)
  
  -- Check for immediate convergence
  let (x_init, r_init, p_init, rz_init, iters_init) =
    if initial_residual < tol then (x0, r0, p0, rz0, 0i32)
    else (x0, r0, p0, rz0, 0i32)

  -- Main iteration loop
  let (x_final, _, _, _, iters) = loop (x, r, p, rz, it) = (x_init, r_init, p_init, rz_init, iters_init)
    while it < max_iter && (f64.sqrt (dotprod r r)) >= tol do
      let q = csr_matvec values col_indices row_offsets p
      let pq = dotprod p q
      let alpha = if pq == 0.0 then 0.0 else rz / pq
      let x_new = map2 (\x_i p_i -> x_i + alpha * p_i) x p
      let r_new = map2 (\r_i q_i -> r_i - alpha * q_i) r q
      let z_new = map2 (/) r_new diag
      let rz_new = dotprod r_new z_new
      let beta = rz_new / rz
      let p_new = map2 (\z_i p_i -> z_i + beta * p_i) z_new p
      in (x_new, r_new, p_new, rz_new, it + 1)

  in (x_final, iters)