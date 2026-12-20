# Configure-only test of the CMSIS-NN provider across configures: what
# nsx_executorch_configure_from_sidecars() selects, then nsx-executorch's
# default (nsx_executorch_default_provider()), as an app that adds
# nsx-executorch after configuring from its sidecars sees them.
#
#   cmake -S tests/sidecar/provider -B <build> -DSIDECARS=<model>.pte.json
#
# Prints "provider=<value>" and "cortex_m_list=[<list>]". tests/sidecar/test_sidecar.cmake configures it
# more than once. -DPOLICY_VERSION=<version> includes the helper with that
# version's policies, as an app with an older cmake_minimum_required does.
cmake_minimum_required(VERSION 3.24)
project(nsx_executorch_sidecar_provider LANGUAGES NONE)
if(DEFINED POLICY_VERSION)
  cmake_policy(VERSION ${POLICY_VERSION})
endif()

# -DPRESET_REGISTER_ALL=<value> sets NSX_EXECUTORCH_REGISTER_ALL_OPS as a normal
# variable before the include, as an app's CMakeLists.txt does.
if(DEFINED PRESET_REGISTER_ALL)
  set(NSX_EXECUTORCH_REGISTER_ALL_OPS ${PRESET_REGISTER_ALL})
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/nsx_executorch_sidecar.cmake")

nsx_executorch_configure_from_sidecars(${SIDECARS})
nsx_executorch_default_provider()
message(NOTICE "provider=${NSX_EXECUTORCH_CMSIS_NN_PROVIDER}")
message(NOTICE "cortex_m_list=[${NSX_EXECUTORCH_CORTEX_M_SELECT_OPS_LIST}]")
