// SPDX-License-Identifier: MIT

package jgpunn.inference;

import de.mirkosertic.bytecoder.api.opencl.Context;
import de.mirkosertic.bytecoder.api.opencl.Platform;
import de.mirkosertic.bytecoder.api.opencl.PlatformFactory;
import de.mirkosertic.bytecoder.core.Slf4JLogger;
import de.mirkosertic.bytecoder.core.backend.opencl.CPUPlatform;
import jgpunn.Stopwatch;
import jgpunn.kernel.DenseKernelBatchCpu;
import jgpunn.kernel.DenseKernelBatchGpu;
import jgpunn.kernel.DenseReLuKernelBatchCpu;
import jgpunn.kernel.DenseReLuKernelBatchGpu;
import jgpunn.util.MathUtil;

import java.io.IOException;

public class BytecoderInferenceEngine implements InferenceEngine {

    private final Model model;

    private final Context context;

    private final Stopwatch stopwatch;

    public BytecoderInferenceEngine(Model model, Stopwatch stopwatch) {
        this.model = model;
        this.stopwatch = stopwatch;

        Platform platform;
        if ("NONE".equals(System.getProperty("OPENCL_PLATFORM"))) {
            System.out.println("Using JVM backend");
            platform = new CPUPlatform(new Slf4JLogger());
        } else {
            System.out.println("Using default backend");
            PlatformFactory factory = PlatformFactory.resolve();
            platform = factory.createPlatform(new Slf4JLogger());
        }
        context = platform.createContext();
    }

    @Override
    public void inferBatch(float[] batchInput, float[] batchOutput, int batchSize) {
        try {
            float[] batchIntermediate = new float[batchSize * model.layer1Bias().length];
            int layer1Size = model.layer1Bias().length;
            int layer2Size = model.layer2Bias().length;

            stopwatch.startTotal();

            boolean gpuKernels = !"CPU".equals(System.getProperty("KERNEL_TARGET"));

            stopwatch.startKernel1();
            if (gpuKernels) {
                context.compute(batchSize * layer1Size,
                        new DenseReLuKernelBatchGpu(batchInput, model.layer1Weights(), model.layer1Bias(), batchIntermediate,
                                Model.INPUT_SIZE, layer1Size));
            } else {
                context.compute(batchSize * layer1Size,
                        new DenseReLuKernelBatchCpu(batchInput, model.layer1Weights(), model.layer1Bias(), batchIntermediate,
                                Model.INPUT_SIZE, layer1Size));
            }
            stopwatch.registerKernel1();

            stopwatch.startKernel2();
            if (gpuKernels) {
                context.compute(batchSize * layer2Size,
                        new DenseKernelBatchGpu(batchIntermediate, model.layer2Weights(), model.layer2Bias(), batchOutput,
                                layer1Size, layer2Size));
            } else {
                context.compute(batchSize * layer2Size,
                        new DenseKernelBatchCpu(batchIntermediate, model.layer2Weights(), model.layer2Bias(), batchOutput,
                                layer1Size, layer2Size));
            }
            stopwatch.registerKernel2();

            stopwatch.registerTotal();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }

        MathUtil.softmaxBatch(batchOutput, batchSize, Model.LAYER2_SIZE);
    }

    @Override
    public void close() throws Exception {
        context.close();
    }
}
