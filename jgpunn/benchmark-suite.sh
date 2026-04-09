#!/bin/bash
JAR="jgpunn-0.1-SNAPSHOT.jar"

OPENCL_PLATFORM_GPU=2
OPENCL_PLATFORM_CPU=3

ITERATIONS=20
CONFIGURATIONS=(bytecoder-jvm bytecoder-opencl-cpu bytecoder-opencl-gpu jocl-bytecoder-kernel-opencl-cpu jocl-handwritten-kernel-opencl-cpu jocl-bytecoder-kernel-opencl-gpu jocl-handwritten-kernel-opencl-gpu)

# Available configurations
function bytecoder-jvm {
  java -cp ./target/"$JAR" -DOPENCL_PLATFORM=NONE -DKERNEL_TARGET=CPU jgpunn.BenchmarkMain
}

function bytecoder-opencl-cpu {
  java -cp ./target/"$JAR" -DOPENCL_PLATFORM="$OPENCL_PLATFORM_CPU" -DKERNEL_TARGET=CPU jgpunn.BenchmarkMain
}

function bytecoder-opencl-gpu {
  java -cp ./target/"$JAR" -DOPENCL_PLATFORM="$OPENCL_PLATFORM_GPU" -DKERNEL_TARGET=GPU jgpunn.BenchmarkMain
}

function jocl-bytecoder-kernel-opencl-cpu {
  java -cp ./target/"$JAR" -DINFERENCE_ENGINE=JOCL -DUSE_BYTECODER_KERNEL=1 -DOPENCL_PLATFORM="$OPENCL_PLATFORM_CPU" -DKERNEL_TARGET=CPU jgpunn.BenchmarkMain
}

function jocl-handwritten-kernel-opencl-cpu {
  java -cp ./target/"$JAR" -DINFERENCE_ENGINE=JOCL -DOPENCL_PLATFORM="$OPENCL_PLATFORM_CPU" -DKERNEL_TARGET=CPU jgpunn.BenchmarkMain
}

function jocl-bytecoder-kernel-opencl-gpu {
  java -cp ./target/"$JAR" -DINFERENCE_ENGINE=JOCL -DUSE_BYTECODER_KERNEL=1 -DOPENCL_PLATFORM="$OPENCL_PLATFORM_GPU" -DKERNEL_TARGET=GPU jgpunn.BenchmarkMain
}

function jocl-handwritten-kernel-opencl-gpu {
  java -cp ./target/"$JAR" -DINFERENCE_ENGINE=JOCL -DOPENCL_PLATFORM="$OPENCL_PLATFORM_GPU" -DKERNEL_TARGET=GPU jgpunn.BenchmarkMain
}

# Run benchmark for each configuration
{
  echo ":: Java Version"
  java -version
  echo

  echo ":: Rebuild"
  mvn clean package

  echo ":: Benchmark"
  for config in "${CONFIGURATIONS[@]}"; do
    echo ":::: ${config}"
    for i in $(seq 1 $ITERATIONS); do
      echo "Iteration #${i}"
      "$config"
    done
    echo
  done
} 2>&1 | tee results.log

