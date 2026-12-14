"""Pure-JAX reference layer.

Every function here is a pure function of its arrays, reads neighbours with
gathers only, and works unchanged in 2D and 3D. The CUDA performance layer is
verified against this code.
"""
