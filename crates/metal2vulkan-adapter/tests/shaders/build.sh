#!/bin/sh
# Rebuilds the SPIR-V files the tests include (glslang's glslangValidator and SPIRV-Tools' spirv-as).
# The *.spv files are ignored by git: add them with `git add -f`.
cd "$(dirname "$0")" || exit 1
set -e
glslangValidator -V triangle.vert -o triangle.vert.spv
glslangValidator -V fill.frag -o fill.frag.spv
# SPIR-V 1.5, as the translator writes it.
for f in zero_shared.comp zero_shared_noindex.comp discard.frag layer.vert features.comp memmodel.comp; do
  glslangValidator -V --target-env vulkan1.2 "$f" -o "$f.spv"
done
# SPIR-V 1.6.
glslangValidator -V --target-env vulkan1.3 discard.frag -o discard16.frag.spv
spirv-as --target-env spv1.5 multi.spvasm -o multi.spvasm.spv
glslangValidator -V eds.vert -o eds.vert.spv
glslangValidator -V eds.frag -o eds.frag.spv
