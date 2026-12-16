#!/bin/sh
# Rebuilds the two SPIR-V files the tests include (glslang's glslangValidator).
cd "$(dirname "$0")" && glslangValidator -V triangle.vert -o triangle.vert.spv && glslangValidator -V fill.frag -o fill.frag.spv
