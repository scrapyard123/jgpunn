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
10. To run benchmarks: run `java -cp target/jgpunn-0.1-SNAPSHOT.jar jgpunn.BenchmarkMain` and compare results with those noted before.
    - If there are no available devices/platforms, install appropriate GPU drivers/CPU runtimes.
    - You can provide `-DOPENCL_PLATFORM=<platform ID>` option to pick non-default OpenCL platform. `NONE` will cause the code to run directly on JVM.
    - To run handwritten OpenCL C version directly on JOCL, provide `-DINFERENCE_ENGINE=JOCL` and `-DOPENCL_PLATFORM=<platform ID>` options.
    - To run Bytecoder version directly on JOCL, in addition to above parameters, add `-DUSE_BYTECODER_KERNEL=1` option.
11. To classify an image: run the JAR file with a path to an image.
