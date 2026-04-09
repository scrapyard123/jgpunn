# NN Inference in Java on GPU (Proof-of-Concept)
Steps to run the project, tested on Linux only:

1. Install Python 3.12 and OpenJDK 21.
2. Go to `tensorflow-example`.
3. Run `python3.12 -m venv venv`.
4. Activate virtual environment `source venv/bin/activate`.
5. Install dependencies `pip install -r requirements.txt`.
6. Run `python train_export.py` to train NN and produce `weights.json` with its weights. Note down the inference results for test input at the end.
7. Run `python input_export.py` to create test data (`input-<digit>.json`).
8. Go to `jgpunn`.
9. Build the project: `mvn clean package`.
10. To run benchmarks: run `./benchmark-suite.sh` to execute all configurations, or invoke `java -cp target/jgpunn-0.1-SNAPSHOT.jar jgpunn.BenchmarkMain` directly with options below.
    - If there are no available devices/platforms, install appropriate GPU drivers/CPU runtimes.
    - `-DOPENCL_PLATFORM=<platform ID>` — pick an OpenCL platform. `NONE` runs directly on the JVM via Bytecoder's CPU backend.
    - `-DINFERENCE_ENGINE=JOCL` — use the JOCL inference engine with handwritten OpenCL C kernels instead of Bytecoder.
    - `-DUSE_BYTECODER_KERNEL=1` — use Bytecoder-generated OpenCL C kernels (only applies to JOCL engine).
    - `-DKERNEL_TARGET=CPU` or `-DKERNEL_TARGET=GPU` (default `GPU`) — selects the weight memory layout and kernel variant:
      - `CPU`: weights stored as `[outputNeurons, inputNeurons]` — sequential access within each work item, cache-friendly for CPU.
      - `GPU`: weights stored as `[inputNeurons, outputNeurons]` — coalesced access across work items, optimised for GPU memory bandwidth.
    - Inference runs in batches of 500 inputs. Batch size is controlled by `BATCH_SIZE` constant in `BenchmarkMain.java`.
11. To classify an image: run the JAR file with a path to an image.
