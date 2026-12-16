#!/bin/bash
# Runs the lavapipe tests under the Khronos validation layer.
# VVL=<dir of an extracted vulkan-validationlayers package> (default /root/gpuport/vvl-dl/x)
VVL=${VVL:-/root/gpuport/vvl-dl/x}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
if [ -d "$VVL/usr/share/vulkan/explicit_layer.d" ]; then
  export VK_LAYER_PATH=$VVL/usr/share/vulkan/explicit_layer.d
  export LD_LIBRARY_PATH=$VVL/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
fi
cd "$(dirname "$0")/.." && cargo test --offline --test vulkan13 --test layouts --test eds --test spirv -- --test-threads=1 "$@"
