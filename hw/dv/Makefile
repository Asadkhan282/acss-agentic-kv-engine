SIM ?= verilator
TOPLEVEL_LANG ?= verilog
VERILOG_SOURCES = \
    $(PWD)/../rtl/kv_unpack_fp4.sv \
    $(PWD)/../rtl/sparse_mask_sched.sv \
    $(PWD)/../rtl/kv_page_lru.sv \
    $(PWD)/../rtl/kv_top.sv
TOPLEVEL = kv_top
MODULE   = test_kv_top
EXTRA_ARGS += --Wno-WIDTH --Wno-LATCH --Wno-UNUSED
include $(shell cocotb-config --makefiles)/Makefile.sim