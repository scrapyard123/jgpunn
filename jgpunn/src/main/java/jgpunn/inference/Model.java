// SPDX-License-Identifier: MIT

package jgpunn.inference;

import jgpunn.util.JacksonUtil;
import tools.jackson.databind.JsonNode;

public record Model(
        float[] layer1Weights,
        float[] layer1Bias,

        float[] layer2Weights,
        float[] layer2Bias
) {

    public static final int IMAGE_SIZE = 28;

    public static final int INPUT_SIZE = IMAGE_SIZE * IMAGE_SIZE;
    public static final int LAYER1_SIZE = 128;
    public static final int LAYER2_SIZE = 10;

    public static Model readFromFile(String path) {
        float[] layer1Weights = new float[INPUT_SIZE * LAYER1_SIZE];
        float[] layer1Bias = new float[LAYER1_SIZE];

        float[] layer2Weights = new float[LAYER1_SIZE * LAYER2_SIZE];
        float[] layer2Bias = new float[LAYER2_SIZE];

        JsonNode node = JacksonUtil.readJson(path);

        boolean gpuLayout = !"CPU".equals(System.getProperty("KERNEL_TARGET"));
        if (gpuLayout) {
            JacksonUtil.fillFlatArray(node.get(0), layer1Weights);
            JacksonUtil.fillFlatArray(node.get(2), layer2Weights);
        } else {
            JacksonUtil.fillFlatArrayTransposed(node.get(0), layer1Weights);
            JacksonUtil.fillFlatArrayTransposed(node.get(2), layer2Weights);
        }
        JacksonUtil.fillArray(node.get(1), layer1Bias);
        JacksonUtil.fillArray(node.get(3), layer2Bias);

        return new Model(layer1Weights, layer1Bias, layer2Weights, layer2Bias);
    }
}
