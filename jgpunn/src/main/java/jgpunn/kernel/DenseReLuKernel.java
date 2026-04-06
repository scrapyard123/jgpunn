// SPDX-License-Identifier: MIT

package jgpunn.kernel;

import de.mirkosertic.bytecoder.api.opencl.Kernel;

import static de.mirkosertic.bytecoder.api.opencl.GlobalFunctions.get_global_id;

public class DenseReLuKernel extends Kernel {

    private final float[] input;
    private final float[] weights;
    private final float[] bias;
    private final float[] output;

    // We cannot use array.length inside kernel
    private final int inputLength;

    public DenseReLuKernel(float[] input, float[] weights, float[] bias, float[] output) {
        this.input = input;
        this.weights = weights;
        this.bias = bias;
        this.output = output;

        inputLength = input.length;
    }

    @Override
    public void processWorkItem() {
        int id = get_global_id(0);
        int offset = id * inputLength;

        float value = bias[id];
        for (int i = 0; i < inputLength; i++) {
            value += input[i] * weights[offset + i];
        }

        // ReLU activation function
        if (value < 0) {
            value = 0;
        }

        output[id] = value;
    }
}
