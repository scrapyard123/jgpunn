// SPDX-License-Identifier: MIT

package jgpunn.inference;

public interface InferenceEngine extends AutoCloseable {
    void infer(float[] input, float[] output);
}
