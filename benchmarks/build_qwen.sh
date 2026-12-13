#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p out/qwen
read -ra includes <<< "$(python -m pybind11 --includes)"
c++ -std=c++17 -O3 -Wall -Wextra -shared -fPIC -pthread -Iinclude "${includes[@]}" \
    benchmarks/qwen_pages.cpp src/block_allocator.cpp src/block_table.cpp \
    -o "out/qwen/_qwen_pages$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
