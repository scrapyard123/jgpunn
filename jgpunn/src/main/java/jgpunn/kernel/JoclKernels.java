// SPDX-License-Identifier: MIT

package jgpunn.kernel;

public final class JoclKernels {

    private JoclKernels() {
    }

    public static final String DENSE_RELU_KERNEL = """
            __kernel void DenseReLuKernel(__global float* bias, __global float* input, int inputLength,
                                          __global float* output, __global float* weights) {
            
                int id = get_global_id(0);
            
                float value = bias[id];
                __global float *weightRow = &weights[id * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += input[i] * weightRow[i];
                }
            
                // ReLU activation function
                value = fmax(0, value);
            
                output[id] = value;
            }
            """.stripIndent();

    public static final String DENSE_KERNEL = """
            __kernel void DenseKernel(__global float* bias, __global float* input, int inputLength,
                                      __global float* output, __global float* weights) {
            
                int id = get_global_id(0);
            
                float value = bias[id];
                __global float *weightRow = &weights[id * inputLength];
                for (int i = 0; i < inputLength; i++) {
                    value += input[i] * weightRow[i];
                }
            
                output[id] = value;
            }
            """.stripIndent();


    public static final String BYTECODER_DENSE_RELU_KERNEL = """
            __kernel void DenseReLuKernel(__global float* bias, __global float* input, int inputLength, __global float* output, __global float* weights) {
                int var0;
                int var1;
                __global float* var2;
                float phi3;
                int phi4;
                float var5;
                float phi6;
                var0 = get_global_id(0);
                var1 = (var0 * inputLength);
                var2 = bias;
                phi3 = var2[var0];
                phi4 = 0;
                L351962798: while(true) {
                 if (phi4 >= inputLength) {
                  If_36_0: {
                   if (phi3 >= 0.0) {
                    phi6 = phi3;
                    goto If_36_0_exit;
                   } else {
                    phi6 = 0.0;
                    goto If_36_0_exit;
                   }
                  }
                  If_36_0_exit:
                  output[var0] = phi6;
                  return;
                 } else {
                  var5 = (phi3 + (input[phi4] * weights[(var1 + phi4)]));
                  phi4 = (phi4 + 1);
                  phi3 = var5;
                  goto L351962798;
                 }
                }
                }
            """.stripIndent();

    public static final String BYTECODER_DENSE_KERNEL = """
            __kernel void DenseKernel(__global float* bias, __global float* input, int inputLength, __global float* output, __global float* weights) {
                int var0;
                int var1;
                __global float* var2;
                float phi3;
                int phi4;
                float var5;
                var0 = get_global_id(0);
                var1 = (var0 * inputLength);
                var2 = bias;
                phi3 = var2[var0];
                phi4 = 0;
                L397071633: while(true) {
                 if (phi4 >= inputLength) {
                  output[var0] = phi3;
                  return;
                 } else {
                  var5 = (phi3 + (input[phi4] * weights[(var1 + phi4)]));
                  phi4 = (phi4 + 1);
                  phi3 = var5;
                  goto L397071633;
                 }
                }
                }
            """.stripIndent();
}
