// SPDX-License-Identifier: MIT

package jgpunn.util;

public final class MathUtil {

    private MathUtil() {
    }

    public record DigitResult(int digit, float probability) {
    }

    public static void softmax(float[] output) {
        float sum = 0;
        for (int i = 0; i < output.length; i++) {
            float exp = (float) Math.exp(output[i]);

            sum += exp;
            output[i] = exp;
        }
        for (int i = 0; i < output.length; i++) {
            output[i] /= sum;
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
