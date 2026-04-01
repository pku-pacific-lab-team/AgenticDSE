"""Canonical overall DSE design space for the public demo profile."""

OVERALL_DESIGN_SPACE = {
    "num_chiplets": [4, 8, 12, 16],
    "num_arrays": [4, 8, 12, 16],
    "num_DRAM_dies": [2, 3, 4, 6],
    "array_width": [16, 32, 64, 128],
    "array_height": [16, 32, 64, 128],
    "sram_size_MB": [64],
    "dram_type": ["HBM3"],
    "d2d_type": ["Standard"],
    "pp": [1],
    "dp": [1],
}
