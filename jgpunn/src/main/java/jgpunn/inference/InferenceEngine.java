// SPDX-License-Identifier: MIT

package jgpunn.inference;

public interface InferenceEngine extends AutoCloseable {
    void inferBatch(float[] batchInput, float[] batchOutput, int batchSize);
}
