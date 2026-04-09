// SPDX-License-Identifier: MIT

package jgpunn.util;

public final class MathUtil {

    private MathUtil() {
    }

    public record DigitResult(int digit, float probability) {
    }

    public static void softmaxBatch(float[] batchOutput, int batchSize, int outputSize) {
        for (int sample = 0; sample < batchSize; sample++) {
            int offset = sample * outputSize;
            float sum = 0;
            for (int i = 0; i < outputSize; i++) {
                float exp = (float) Math.exp(batchOutput[offset + i]);
                sum += exp;
                batchOutput[offset + i] = exp;
            }
            for (int i = 0; i < outputSize; i++) {
                batchOutput[offset + i] /= sum;
            }
        }
    }

    public static DigitResult determineDigit(float[] output) {
        int maxIdx = 0;
        float max = output[0];

        for (int i = 1; i < output.length; i++) {
            if (output[i] > max) {
                maxIdx = i;
                max = output[i];
            }
        }

        return new DigitResult(maxIdx, max);
    }
}
