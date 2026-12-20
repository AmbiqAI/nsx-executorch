# What a cortex_m or cortex_m_ns select list asks a build to register.
#
# Copyright 2026 Ambiq. All Rights Reserved.

include_guard(GLOBAL)

# nsx_executorch_select_mode(<out_var> <value>)
#
# Sets <out_var> to ALL (an empty value: every operator of the namespace),
# NONE (the value NONE: none, and no registration library) or LIST (anything
# else: the operators it names, each checked against the schema). Only an empty
# value means all. A value CMake would read as false in if() (OFF, 0, NO, N,
# FALSE, IGNORE, *-NOTFOUND) is a LIST like any other, so it fails the schema
# check instead of quietly registering every operator.
function(nsx_executorch_select_mode out_var value)
  if(value STREQUAL "")
    set(${out_var} ALL PARENT_SCOPE)
  elseif(value STREQUAL "NONE")
    set(${out_var} NONE PARENT_SCOPE)
  else()
    set(${out_var} LIST PARENT_SCOPE)
  endif()
endfunction()
