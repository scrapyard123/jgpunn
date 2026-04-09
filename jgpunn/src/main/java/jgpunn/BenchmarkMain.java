// SPDX-License-Identifier: MIT

package jgpunn;

import jgpunn.inference.BytecoderInferenceEngine;
import jgpunn.inference.InferenceEngine;
import jgpunn.inference.JoclInferenceEngine;
import jgpunn.inference.Model;
import jgpunn.util.JacksonUtil;
import jgpunn.util.MathUtil;
import tools.jackson.databind.JsonNode;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

public final class BenchmarkMain {

    // Number of digits processed in a single batch
    private static final int BATCH_SIZE = 500;

    private BenchmarkMain() {
    }

    public static void main(String[] args) throws Exception {
        // Input/output for the model
        int[] digits = new int[]{7, 2, 1};

        Map<Integer, float[]> input = new HashMap<>();

        // Read the input images
        for (int digit : digits) {
            float[] buffer = new float[Model.INPUT_SIZE];

            JsonNode node = JacksonUtil.readJson("../tensorflow-example/input-" + digit + ".json");
            JacksonUtil.fillFlatArray(node, buffer);

            input.put(digit, buffer);
        }

        // Build a random batch of BATCH_SIZE digits drawn from the available ones
        Random random = new Random(42);
        int[] batchDigits = new int[BATCH_SIZE];
        for (int b = 0; b < BATCH_SIZE; b++) {
            batchDigits[b] = digits[random.nextInt(digits.length)];
        }

        // Build flattened batch input: one input vector per slot
        float[] batchInput = new float[BATCH_SIZE * Model.INPUT_SIZE];
        for (int b = 0; b < BATCH_SIZE; b++) {
            System.arraycopy(input.get(batchDigits[b]), 0, batchInput, b * Model.INPUT_SIZE, Model.INPUT_SIZE);
        }
        float[] batchOutput = new float[BATCH_SIZE * Model.LAYER2_SIZE];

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
                inferenceEngine.inferBatch(batchInput, batchOutput, BATCH_SIZE);

                // Validate each result in the batch
                for (int b = 0; b < BATCH_SIZE; b++) {
                    float[] singleOutput = Arrays.copyOfRange(batchOutput, b * Model.LAYER2_SIZE, (b + 1) * Model.LAYER2_SIZE);
                    MathUtil.DigitResult result = MathUtil.determineDigit(singleOutput);

                    if (result.digit() != batchDigits[b]) {
                        throw new IllegalStateException("Results are different: " + result.digit() + " vs " + batchDigits[b]);
                    }
                }
            }
        }

        // Print out metrics
        System.out.println("Running Time: " + stopwatch);
        System.out.println("Batch digits: " + Arrays.toString(batchDigits));
        // for (float v : batchOutput) {
        //     System.out.print(v + " ");
        // }
        // System.out.println();
    }
}
