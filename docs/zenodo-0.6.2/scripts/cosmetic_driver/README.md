# cosmetic_driver

Runs `image::cosmetic_correction_cfa` of v0.6.1 and of v0.6.2 on one frame, so that the single-frame
numbers of the paper come from the C++ code itself and not from a model.

- `old_v061_cfa.inc`: lines 12–277 of `tile_compile_cpp/src/image/processing.cpp` at the parent of
  commit e5012814 (`git show e5012814^:tile_compile_cpp/src/image/processing.cpp`), wrapped in
  `namespace old_v061`. This is the v0.6.1 function with its hot and cold branches and its border handling.
- `cosmetic_driver.cpp`: reads a raw little-endian float32 frame and writes both outputs.
  The v0.6.2 function comes from the library.

Build against the library of commit e5012814 (from `tile_compile_cpp/`, after the normal CMake build):

```
D=../docs/zenodo-0.6.2/scripts/cosmetic_driver
g++ -std=gnu++20 -O2 -fopenmp -Iinclude -Ibuild/generated $(pkg-config --cflags opencv4 eigen3) -I$D \
  $D/cosmetic_driver.cpp build/libtile_compile_lib.a $(pkg-config --libs opencv4) \
  -lcrypto -lcfitsio -lyaml-cpp -lz -L/usr/local/cuda/lib64 -lcudart -Wl,-rpath,/usr/local/cuda/lib64 \
  -o cosmetic_driver
```

You need `-lcudart` only for a CUDA build of the library. Then run
`python ../measure_cosmetic_frame_cpp.py ./cosmetic_driver CAL_FRAME.fit WORKDIR`.
The paper used frame `outputs/calibrated/cal_00300.fit` of run `m31x_darkscale_20261222_140222`.
