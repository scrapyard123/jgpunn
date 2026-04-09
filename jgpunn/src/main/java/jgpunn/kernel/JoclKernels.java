// SPDX-License-Identifier: MIT

package jgpunn.kernel;

public final class JoclKernels {

    private JoclKernels() {
    }

    // weights layout: [inputLength, outputLength] — coalesced across work items on GPU
    public static final String DENSE_RELU_KERNEL_BATCH_GPU = """
            __kernel void DenseReLuKernelBatch(__global float* bias, __global float* input, int inputLength,
                                               __global float* output, int outputLength, __global float* weights) {

                int id = get_global_id(0);
                int sample = id / outputLength;
                int neuron = id % outputLength;

                float value = bias[neuron];
                __global float *inputRow = &input[sample * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += inputRow[i] * weights[i * outputLength + neuron];
                }

                // ReLU activation function
                value = fmax(0, value);

                output[id] = value;
            }
            """.stripIndent();

    // weights layout: [inputLength, outputLength] — coalesced across work items on GPU
    public static final String DENSE_KERNEL_BATCH_GPU = """
            __kernel void DenseKernelBatch(__global float* bias, __global float* input, int inputLength,
                                           __global float* output, int outputLength, __global float* weights) {

                int id = get_global_id(0);
                int sample = id / outputLength;
                int neuron = id % outputLength;

                float value = bias[neuron];
                __global float *inputRow = &input[sample * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += inputRow[i] * weights[i * outputLength + neuron];
                }

                output[id] = value;
            }
            """.stripIndent();

    // weights layout: [outputLength, inputLength] — sequential access within a work item, CPU cache-friendly
    public static final String DENSE_RELU_KERNEL_BATCH_CPU = """
            __kernel void DenseReLuKernelBatch(__global float* bias, __global float* input, int inputLength,
                                               __global float* output, int outputLength, __global float* weights) {

                int id = get_global_id(0);
                int sample = id / outputLength;
                int neuron = id % outputLength;

                float value = bias[neuron];
                __global float *inputRow = &input[sample * inputLength];
                __global float *weightRow = &weights[neuron * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += inputRow[i] * weightRow[i];
                }

                // ReLU activation function
                value = fmax(0, value);

                output[id] = value;
            }
            """.stripIndent();

    // weights layout: [outputLength, inputLength] — sequential access within a work item, CPU cache-friendly
    public static final String DENSE_KERNEL_BATCH_CPU = """
            __kernel void DenseKernelBatch(__global float* bias, __global float* input, int inputLength,
                                           __global float* output, int outputLength, __global float* weights) {

                int id = get_global_id(0);
                int sample = id / outputLength;
                int neuron = id % outputLength;

                float value = bias[neuron];
                __global float *inputRow = &input[sample * inputLength];
                __global float *weightRow = &weights[neuron * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += inputRow[i] * weightRow[i];
                }

                output[id] = value;
            }
            """.stripIndent();

    public static final String BYTECODER_DENSE_RELU_KERNEL_BATCH_CPU = """
            __kernel void BytecoderKernel(__global float* bias, __global float* input, int inputLength, __global float* output, int outputLength, __global float* weights) {
                int var0;
                int var1;
                int var2;
                __global float* var3;
                float var4;
                int var5;
                int var6;
                float phi7;
                int phi8;
                float var9;
                float phi10;
                var0 = get_global_id(0);
                var1 = (int)(var0 / outputLength);
                var2 = (var0 % outputLength);
                var3 = bias;
                var4 = var3[var2];
                var5 = (var1 * inputLength);
                var6 = (var2 * inputLength);
                phi7 = var4;
                phi8 = 0;
                L1651162064: while(true) {
                 if (phi8 >= inputLength) {
                  If_51_0: {
                   if (phi7 >= 0.0) {
                    phi10 = phi7;
                    goto If_51_0_exit;
                   } else {
                    phi10 = 0.0;
                    goto If_51_0_exit;
                   }
                  }
                  If_51_0_exit:
                  output[var0] = phi10;
                  return;
                 } else {
                  var9 = (phi7 + (input[(var5 + phi8)] * weights[(var6 + phi8)]));
                  phi8 = (phi8 + 1);
                  phi7 = var9;
                  goto L1651162064;
                 }
                }
                }
            """.stripIndent();

    public static final String BYTECODER_DENSE_KERNEL_BATCH_CPU = """
            __kernel void BytecoderKernel(__global float* bias, __global float* input, int inputLength, __global float* output, int outputLength, __global float* weights) {
                int var0;
                int var1;
                int var2;
                __global float* var3;
                float var4;
                int var5;
                int var6;
                float phi7;
                int phi8;
                float var9;
                var0 = get_global_id(0);
                var1 = (int)(var0 / outputLength);
                var2 = (var0 % outputLength);
                var3 = bias;
                var4 = var3[var2];
                var5 = (var1 * inputLength);
                var6 = (var2 * inputLength);
                phi7 = var4;
                phi8 = 0;
                L1825445620: while(true) {
                 if (phi8 >= inputLength) {
                  output[var0] = phi7;
                  return;
                 } else {
                  var9 = (phi7 + (input[(var5 + phi8)] * weights[(var6 + phi8)]));
                  phi8 = (phi8 + 1);
                  phi7 = var9;
                  goto L1825445620;
                 }
                }
                }
            """.stripIndent();

    public static final String BYTECODER_DENSE_RELU_KERNEL_BATCH_GPU = """
            __kernel void BytecoderKernel(__global float* bias, __global float* input, int inputLength, __global float* output, int outputLength, __global float* weights) {
                int var0;
                int var1;
                int var2;
                __global float* var3;
                float var4;
                int var5;
                float phi6;
                int phi7;
                float var8;
                float phi9;
                var0 = get_global_id(0);
                var1 = (int)(var0 / outputLength);
                var2 = (var0 % outputLength);
                var3 = bias;
                var4 = var3[var2];
                var5 = (var1 * inputLength);
                phi6 = var4;
                phi7 = 0;
                L629454893: while(true) {
                 if (phi7 >= inputLength) {
                  If_49_0: {
                   if (phi6 >= 0.0) {
                    phi9 = phi6;
                    goto If_49_0_exit;
                   } else {
                    phi9 = 0.0;
                    goto If_49_0_exit;
                   }
                  }
                  If_49_0_exit:
                  output[var0] = phi9;
                  return;
                 } else {
                  var8 = (phi6 + (input[(var5 + phi7)] * weights[((phi7 * outputLength) + var2)]));
                  phi7 = (phi7 + 1);
                  phi6 = var8;
                  goto L629454893;
                 }
                }
                }
            """.stripIndent();

    public static final String BYTECODER_DENSE_KERNEL_BATCH_GPU = """
            __kernel void BytecoderKernel(__global float* bias, __global float* input, int inputLength, __global float* output, int outputLength, __global float* weights) {
                int var0;
                int var1;
                int var2;
                __global float* var3;
                float var4;
                int var5;
                float phi6;
                int phi7;
                float var8;
                var0 = get_global_id(0);
                var1 = (int)(var0 / outputLength);
                var2 = (var0 % outputLength);
                var3 = bias;
                var4 = var3[var2];
                var5 = (var1 * inputLength);
                phi6 = var4;
                phi7 = 0;
                L1033638837: while(true) {
                 if (phi7 >= inputLength) {
                  output[var0] = phi6;
                  return;
                 } else {
                  var8 = (phi6 + (input[(var5 + phi7)] * weights[((phi7 * outputLength) + var2)]));
                  phi7 = (phi7 + 1);
                  phi6 = var8;
                  goto L1033638837;
                 }
                }
                }
            """.stripIndent();
}
