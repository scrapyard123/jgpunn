// SPDX-License-Identifier: MIT

package jgpunn.util;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

import java.io.File;

public final class JacksonUtil {

    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    private JacksonUtil() {
    }

    public static JsonNode readJson(String path) {
        return OBJECT_MAPPER.readTree(new File(path));
    }

    public static void fillFlatArray(JsonNode source, float[] target) {
        for (int subArrayIdx = 0; subArrayIdx < source.size(); subArrayIdx++) {
            JsonNode subArray = source.get(subArrayIdx);
            for (int i = 0; i < subArray.size(); i++) {
                target[subArrayIdx * subArray.size() + i] = subArray.get(i).asFloat();
            }
        }
    }

    public static void fillFlatArrayTransposed(JsonNode source, float[] target) {
        for (int subArrayIdx = 0; subArrayIdx < source.size(); subArrayIdx++) {
            JsonNode subArray = source.get(subArrayIdx);
            for (int i = 0; i < subArray.size(); i++) {
                target[i * source.size() + subArrayIdx] = subArray.get(i).asFloat();
            }
        }
    }

    public static void fillArray(JsonNode source, float[] target) {
        for (int i = 0; i < source.size(); i++) {
            target[i] = source.get(i).asFloat();
        }
    }
}
