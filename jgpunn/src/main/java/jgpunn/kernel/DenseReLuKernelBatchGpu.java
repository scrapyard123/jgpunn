// SPDX-License-Identifier: MIT

package jgpunn.kernel;

import de.mirkosertic.bytecoder.api.opencl.Kernel;

import static de.mirkosertic.bytecoder.api.opencl.GlobalFunctions.get_global_id;

public class DenseReLuKernelBatchGpu extends Kernel {

    private final float[] input;
    private final float[] weights;
    private final float[] bias;
    private final float[] output;

    // We cannot use array.length inside kernel
    private final int inputLength;
    private final int outputLength;

    public DenseReLuKernelBatchGpu(float[] input, float[] weights, float[] bias, float[] output,
                                    int inputLength, int outputLength) {
        this.input = input;
        this.weights = weights;
        this.bias = bias;
        this.output = output;
        this.inputLength = inputLength;
        this.outputLength = outputLength;
    }

    @Override
    public void processWorkItem() {
        int id = get_global_id(0);  // flat index: sample * outputLength + neuron
        int sample = id / outputLength;
        int neuron = id % outputLength;

        // weights layout: [inputLength, outputLength] — coalesced across work items
        float value = bias[neuron];
        int inputOffset = sample * inputLength;
        for (int i = 0; i < inputLength; i++) {
            value += input[inputOffset + i] * weights[i * outputLength + neuron];
        }

        // ReLU activation function
        if (value < 0) {
            value = 0;
        }

        output[id] = value;
    }
}
