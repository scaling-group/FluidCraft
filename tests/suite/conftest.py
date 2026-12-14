import jax

# The reference layer is verified in double precision.
jax.config.update("jax_enable_x64", True)
