// SPDX-License-Identifier: MIT

package jgpunn;

public class Stopwatch {

    private long totalStartTime = 0;
    private long totalTime = 0;

    private long kernel1StartTime = 0;
    private long kernel1Time = 0;
    private long kernel2StartTime = 0;
    private long kernel2Time = 0;

    private long memoryWriteStartTime = 0;
    private long memoryWriteTime = 0;

    private long calculationStartTime = 0;
    private long calculationTime = 0;

    private long memoryReadStartTime = 0;
    private long memoryReadTime = 0;

    private long memoryReleaseStartTime = 0;
    private long memoryReleaseTime = 0;

    private long compilationStartTime = 0;
    private long compilationTime = 0;


    public void startTotal() {
        totalStartTime = System.currentTimeMillis();
    }

    public void registerTotal() {
        totalTime += System.currentTimeMillis() - totalStartTime;
    }


    public void startKernel1() {
        kernel1StartTime = System.currentTimeMillis();
    }

    public void registerKernel1() {
        kernel1Time += System.currentTimeMillis() - kernel1StartTime;
    }

    public void startKernel2() {
        kernel2StartTime = System.currentTimeMillis();
    }

    public void registerKernel2() {
        kernel2Time += System.currentTimeMillis() - kernel2StartTime;
    }


    public void startMemoryWrite() {
        memoryWriteStartTime = System.currentTimeMillis();
    }

    public void registerMemoryWrite() {
        memoryWriteTime += System.currentTimeMillis() - memoryWriteStartTime;
    }

    public void startCalculation() {
        calculationStartTime = System.currentTimeMillis();
    }

    public void registerCalculation() {
        calculationTime += System.currentTimeMillis() - calculationStartTime;
    }


    public void startMemoryRead() {
        memoryReadStartTime = System.currentTimeMillis();
    }

    public void registerMemoryRead() {
        memoryReadTime += System.currentTimeMillis() - memoryReadStartTime;
    }


    public void startMemoryRelease() {
        memoryReleaseStartTime = System.currentTimeMillis();
    }

    public void registerMemoryRelease() {
        memoryReleaseTime += System.currentTimeMillis() - memoryReleaseStartTime;
    }

    public void startCompilation() {
        compilationStartTime = System.currentTimeMillis();
    }

    public void registerCompilation() {
        compilationTime += System.currentTimeMillis() - compilationStartTime;
    }

    @Override
    public String toString() {
        return "Stopwatch[total=" + (totalTime + compilationTime) +
                ": kernel1=" + kernel1Time + ", kernel2=" + kernel2Time + ", comp=" + compilationTime +
                ": write=" + memoryWriteTime + ", calc=" + calculationTime +
                ", read=" + memoryReadTime + ", release=" + memoryReleaseTime +
                "]";
    }
}
