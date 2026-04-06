// SPDX-License-Identifier: MIT

package jgpunn;

import jgpunn.inference.BytecoderInferenceEngine;
import jgpunn.inference.InferenceEngine;
import jgpunn.inference.JoclInferenceEngine;
import jgpunn.inference.Model;
import jgpunn.util.JacksonUtil;
import jgpunn.util.MathUtil;
import tools.jackson.databind.JsonNode;

import java.util.HashMap;
import java.util.Map;

public final class BenchmarkMain {

    private BenchmarkMain() {
    }

    public static void main(String[] args) throws Exception {
        // Input/output for the model
        int[] digits = new int[]{7, 2, 1};

        Map<Integer, float[]> input = new HashMap<>();
        float[] output = new float[Model.LAYER2_SIZE];

        // Read the input images
        for (int digit : digits) {
            float[] buffer = new float[Model.INPUT_SIZE];

            JsonNode node = JacksonUtil.readJson("../tensorflow-example/input-" + digit + ".json");
            JacksonUtil.fillFlatArray(node, buffer);

            input.put(digit, buffer);
        }

        // Setup model and inference engine
        Model model = Model.readFromFile("../tensorflow-example/weights.json");

        Stopwatch stopwatch = new Stopwatch();
        InferenceEngine inferenceEngine;
        if ("JOCL".equals(System.getProperty("INFERENCE_ENGINE"))) {
            System.out.println("Using JOCL inference engine");
            inferenceEngine = new JoclInferenceEngine(model, stopwatch);
        } else {
            System.out.println("Using Bytecoder inference engine");
            inferenceEngine = new BytecoderInferenceEngine(model, stopwatch);
        }

        // Run benchmark
        try (inferenceEngine) {
            for (int i = 0; i < 1_000; i++) {
                int digit = digits[i % digits.length];

                inferenceEngine.infer(input.get(digit), output);
                MathUtil.DigitResult result = MathUtil.determineDigit(output);

                if (result.digit() != digit) {
                    throw new IllegalStateException("Results are different: " + result.digit() + " vs " + digit);
                }
            }
        }

        // Print out metrics
        System.out.println("Running Time: " + stopwatch);
        System.out.println("Digit: " + digits[(1_000 - 1) % digits.length]);
        for (float v : output) {
            System.out.print(v + " ");
        }
        System.out.println();
    }
}
