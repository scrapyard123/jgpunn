// SPDX-License-Identifier: MIT

package jgpunn.inference;

import de.mirkosertic.bytecoder.api.opencl.Context;
import de.mirkosertic.bytecoder.api.opencl.Platform;
import de.mirkosertic.bytecoder.api.opencl.PlatformFactory;
import de.mirkosertic.bytecoder.core.Slf4JLogger;
import de.mirkosertic.bytecoder.core.backend.opencl.CPUPlatform;
import jgpunn.Stopwatch;
import jgpunn.kernel.DenseKernel;
import jgpunn.kernel.DenseReLuKernel;
import jgpunn.util.MathUtil;

import java.io.IOException;

public class BytecoderInferenceEngine implements InferenceEngine {

    private final Model model;
    private final float[] intermediate;

    private final Context context;

    private final Stopwatch stopwatch;

    public BytecoderInferenceEngine(Model model, Stopwatch stopwatch) {
        this.model = model;
        this.stopwatch = stopwatch;

        intermediate = new float[model.layer1Bias().length];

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
    public void infer(float[] input, float[] output) {
        try {
            stopwatch.startTotal();

            stopwatch.startKernel1();
            context.compute(model.layer1Bias().length, new DenseReLuKernel(input, model.layer1Weights(), model.layer1Bias(), intermediate));
            stopwatch.registerKernel1();

            stopwatch.startKernel2();
            context.compute(model.layer2Bias().length, new DenseKernel(intermediate, model.layer2Weights(), model.layer2Bias(), output));
            stopwatch.registerKernel2();

            stopwatch.registerTotal();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }

        MathUtil.softmax(output);
    }

    @Override
    public void close() throws Exception {
        context.close();
    }
}
