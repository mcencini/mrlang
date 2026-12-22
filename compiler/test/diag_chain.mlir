// The spike operator in the mri dialect: two diagonal operators composed and its
// adjoint.  The adjoint function is not written out: it is `mri.adjoint` of
// the same composition, and the compiler derives it.
//
//   mrlang-opt diag_chain.mlir --canonicalize --mri-lower-to-linalg \
//       --linalg-fuse-elementwise-ops
//
// leaves one linalg.generic per function and no mri op.

func.func @mrlang_diag_chain_apply(
    %x_m: memref<?xcomplex<f32>>, %a_m: memref<?xcomplex<f32>>,
    %b_m: memref<?xcomplex<f32>>, %out_m: memref<?xcomplex<f32>>) {
  %x = bufferization.to_tensor %x_m restrict : memref<?xcomplex<f32>>
  %a = bufferization.to_tensor %a_m restrict : memref<?xcomplex<f32>>
  %b = bufferization.to_tensor %b_m restrict : memref<?xcomplex<f32>>
  %A = mri.multiply %a : tensor<?xcomplex<f32>> as !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %B = mri.multiply %b : tensor<?xcomplex<f32>> as !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %AB = mri.compose %A, %B : !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>, !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %y = mri.apply %AB, %x : !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>, tensor<?xcomplex<f32>>
  bufferization.materialize_in_destination %y in restrict writable %out_m
      : (tensor<?xcomplex<f32>>, memref<?xcomplex<f32>>) -> ()
  return
}

func.func @mrlang_diag_chain_adjoint(
    %y_m: memref<?xcomplex<f32>>, %a_m: memref<?xcomplex<f32>>,
    %b_m: memref<?xcomplex<f32>>, %out_m: memref<?xcomplex<f32>>) {
  %y = bufferization.to_tensor %y_m restrict : memref<?xcomplex<f32>>
  %a = bufferization.to_tensor %a_m restrict : memref<?xcomplex<f32>>
  %b = bufferization.to_tensor %b_m restrict : memref<?xcomplex<f32>>
  %A = mri.multiply %a : tensor<?xcomplex<f32>> as !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %B = mri.multiply %b : tensor<?xcomplex<f32>> as !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %AB = mri.compose %A, %B : !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>, !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %ABH = mri.adjoint %AB : !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>
  %x = mri.apply %ABH, %y : !mri.linop<tensor<?xcomplex<f32>> -> tensor<?xcomplex<f32>>>, tensor<?xcomplex<f32>>
  bufferization.materialize_in_destination %x in restrict writable %out_m
      : (tensor<?xcomplex<f32>>, memref<?xcomplex<f32>>) -> ()
  return
}
