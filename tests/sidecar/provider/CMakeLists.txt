# Configure-only test of the CMSIS-NN provider across configures: what
# nsx_executorch_configure_from_sidecars() selects, then nsx-executorch's
# default (nsx_executorch_default_provider()), as an app that adds
# nsx-executorch after configuring from its sidecars sees them.
#
#   cmake -S tests/sidecar/provider -B <build> -DSIDECARS=<model>.pte.json
#
# Prints "provider=<value>". tests/sidecar/test_sidecar.cmake configures it
# more than once.
cmake_minimum_required(VERSION 3.24)
project(nsx_executorch_sidecar_provider LANGUAGES NONE)

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/nsx_executorch_sidecar.cmake")

nsx_executorch_configure_from_sidecars(${SIDECARS})
nsx_executorch_default_provider()
message(NOTICE "provider=${NSX_EXECUTORCH_CMSIS_NN_PROVIDER}")
