puff.c and puff.h, unaltered, from zlib 1.3.1 `contrib/puff`
(https://github.com/madler/zlib/tree/v1.3.1/contrib/puff, zlib licence):
a small inflater.  The CUDA runtime (runtime/cuda/driver.c) uses it to
unpack the kernels' PTX text, which the libraries store deflated
(src/mrlang/_compile.py, `_deflate_images`).
