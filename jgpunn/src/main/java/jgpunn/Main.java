// SPDX-License-Identifier: MIT

package jgpunn;

import jgpunn.inference.BytecoderInferenceEngine;
import jgpunn.inference.InferenceEngine;
import jgpunn.inference.Model;
import jgpunn.util.MathUtil;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;

public final class Main {

    private Main() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: image");
        }

        // Load image as flat float array
        float[] input = loadImage(args[0]);
        float[] output = new float[Model.LAYER2_SIZE];

        // Load model and run inference
        Model model = Model.readFromFile("../tensorflow-example/weights.json");
        Stopwatch stopwatch = new Stopwatch();

        try (InferenceEngine inferenceEngine = new BytecoderInferenceEngine(model, stopwatch)) {
            inferenceEngine.inferBatch(input, output, 1);
        }

        // Determine what digit matches the best
        MathUtil.DigitResult result = MathUtil.determineDigit(output);

        System.out.println("Running Time: " + stopwatch);
        System.out.println(args[0] + " is " + result.digit() + " (probability " + (result.probability() * 100) + "%)");
    }

    public static float[] loadImage(String path) throws IOException {
        BufferedImage original = ImageIO.read(new File(path));
        if (original == null) {
            throw new IOException("Could not read image: " + path);
        }

        // Convert to grayscale
        BufferedImage gray = new BufferedImage(original.getWidth(), original.getHeight(), BufferedImage.TYPE_BYTE_GRAY);

        Graphics2D gGray = gray.createGraphics();
        gGray.drawImage(original, 0, 0, null);
        gGray.dispose();

        // Scale to 28x28
        BufferedImage resized = new BufferedImage(28, 28, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D gResize = resized.createGraphics();

        gResize.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        gResize.drawImage(gray, 0, 0, 28, 28, null);
        gResize.dispose();

        // To simplify debugging
        ImageIO.write(resized, "PNG", new File("transformed.png"));

        // Flatten to float array
        float[] result = new float[28 * 28];
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                int pixel = resized.getRaster().getSample(x, y, 0);
                result[y * 28 + x] = 1.0f - pixel / 255.0f;
            }
        }

        return result;
    }
}
