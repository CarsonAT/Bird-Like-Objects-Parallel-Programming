using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

[RequireComponent(typeof(BoidManager))]
public class BoidBenchmarkRunner : MonoBehaviour
{
    [Header("Sweep 1: Dataset Size Scaling")]
    public int[] testCounts = { 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072 };
    public int maxCpuSeqCount = 4096;
    public int maxCpuParallelCount = 8192;

    [Header("Sweep 2: CPU Strong Scaling (Varying Threads)")]
    public int cpuThreadSweepBoidCount = 4096;
    public int[] cpuThreadCounts = { 1, 2, 4, 8, 16 };

    [Header("Sweep 3: GPU Workgroup Scaling")]
    public int gpuGroupSweepBoidCount = 65536;
    public int[] gpuGroupSizes = { 32, 64, 128, 256, 512 };

    [Header("Sampling")]
    public int warmupFrames = 25;
    public int sampleFrames = 50;
    public int cpuSampleFrames = 15;

    private BoidManager manager;
    private bool isRunning;
    private string statusText = "Press [B] to run full benchmark";
    private string lastSavedPath = "";

    void Awake()
    {
        manager = GetComponent<BoidManager>();
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.B) && !isRunning)
        {
            StartCoroutine(RunFullBenchmark());
        }
    }

    IEnumerator RunFullBenchmark()
    {
        isRunning = true;

        // Save original state
        int origVSync = QualitySettings.vSyncCount;
        int origTargetFps = Application.targetFrameRate;
        bool origHover = manager.interactOnHover;
        int origCount = manager.boidCount;
        int origCpuThreads = manager.cpuThreadCount;
        int origGpuGroup = manager.gpuGroupSize;
        var origSim = manager.currentMode;
        var origBehavior = manager.behaviorMode;

        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        manager.interactOnHover = false;

        string folder = Path.Combine(Directory.GetParent(Application.dataPath).FullName, "Benchmarks");
        Directory.CreateDirectory(folder);
        string timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
        lastSavedPath = Path.Combine(folder, $"boid_benchmarks_{timestamp}.csv");

        string gpuName = SystemInfo.graphicsDeviceName.Replace(",", "");
        string cpuName = SystemInfo.processorType.Replace(",", "");
        var behaviors = new[] { BoidManager.BehaviorMode.AirFlock, BoidManager.BehaviorMode.GroundHerd };

        using (StreamWriter writer = new StreamWriter(lastSavedPath))
        {
            writer.WriteLine("SweepType,BoidCount,ComputeMode,BehaviorMode,Threads,AvgMs,MinMs,MaxMs,P95Ms,AvgFPS,GPU,CPU");

            // =================================================================
            // SWEEP 1: DATASET SIZE SCALING (N = 1024 .. 131072)
            // =================================================================
            manager.gpuGroupSize = 256;
            manager.cpuThreadCount = 16;

            var modes = new[]
            {
                BoidManager.SimMode.GPUSpatialGrid,
                BoidManager.SimMode.GPUTiled,
                BoidManager.SimMode.GPUNaive,
                BoidManager.SimMode.CPUParallel,
                BoidManager.SimMode.CPUSequential
            };

            foreach (var behavior in behaviors)
            {
                foreach (int count in testCounts)
                {
                    manager.behaviorMode = behavior;
                    manager.ReinitializeBoids(count);

                    foreach (var mode in modes)
                    {
                        if (mode == BoidManager.SimMode.CPUSequential && count > maxCpuSeqCount) continue;
                        if (mode == BoidManager.SimMode.CPUParallel && count > maxCpuParallelCount) continue;

                        int threadLabel = (mode == BoidManager.SimMode.CPUSequential) ? 1 :
                                          (mode == BoidManager.SimMode.CPUParallel) ? manager.cpuThreadCount : 256;

                        bool isCpu = (mode == BoidManager.SimMode.CPUSequential || mode == BoidManager.SimMode.CPUParallel);
                        int warm = isCpu ? 5 : (count >= 65536 ? 12 : warmupFrames);
                        int samples = isCpu ? cpuSampleFrames : (count >= 65536 ? 25 : sampleFrames);

                        manager.SetModes(mode, behavior);
                        statusText = $"[1/3 Size] {behavior} | {mode} | N={count}";
                        yield return StartCoroutine(MeasureAndWrite(writer, "DatasetSize", count, mode, behavior, threadLabel, warm, samples, gpuName, cpuName));
                    }
                }
            }

            // =================================================================
            // SWEEP 2: CPU STRONG SCALING (Varying Threads p = 1, 2, 4, 8, 16)
            // =================================================================
            foreach (var behavior in behaviors)
            {
                manager.behaviorMode = behavior;
                manager.ReinitializeBoids(cpuThreadSweepBoidCount);

                // Baseline T_seq
                manager.SetModes(BoidManager.SimMode.CPUSequential, behavior);
                statusText = $"[2/3 CPU Threads] {behavior} | CPUSequential (1T) | N={cpuThreadSweepBoidCount}";
                yield return StartCoroutine(MeasureAndWrite(writer, "CPUThreads", cpuThreadSweepBoidCount, BoidManager.SimMode.CPUSequential, behavior, 1, 5, cpuSampleFrames, gpuName, cpuName));

                // Parallel sweep
                foreach (int p in cpuThreadCounts)
                {
                    manager.cpuThreadCount = p;
                    manager.SetModes(BoidManager.SimMode.CPUParallel, behavior);
                    statusText = $"[2/3 CPU Threads] {behavior} | CPUParallel ({p}T) | N={cpuThreadSweepBoidCount}";
                    yield return StartCoroutine(MeasureAndWrite(writer, "CPUThreads", cpuThreadSweepBoidCount, BoidManager.SimMode.CPUParallel, behavior, p, 5, cpuSampleFrames, gpuName, cpuName));
                }
            }

            // =================================================================
            // SWEEP 3: GPU WORKGROUP SIZE SCALING (32, 64, 128, 256, 512)
            // =================================================================
            foreach (var behavior in behaviors)
            {
                manager.behaviorMode = behavior;
                manager.ReinitializeBoids(gpuGroupSweepBoidCount);

                foreach (int grp in gpuGroupSizes)
                {
                    manager.gpuGroupSize = grp;
                    manager.SetModes(BoidManager.SimMode.GPUTiled, behavior);
                    statusText = $"[3/3 GPU Group] {behavior} | GPUTiled (Grp {grp}) | N={gpuGroupSweepBoidCount}";
                    yield return StartCoroutine(MeasureAndWrite(writer, "GPUGroupSize", gpuGroupSweepBoidCount, BoidManager.SimMode.GPUTiled, behavior, grp, 15, 35, gpuName, cpuName));
                }
            }
        }

        // Restore original settings
        QualitySettings.vSyncCount = origVSync;
        Application.targetFrameRate = origTargetFps;
        manager.interactOnHover = origHover;
        manager.cpuThreadCount = origCpuThreads;
        manager.gpuGroupSize = origGpuGroup;
        manager.behaviorMode = origBehavior;
        manager.ReinitializeBoids(origCount);
        manager.SetModes(origSim, origBehavior);

        statusText = $"Done! Saved to Benchmarks/{Path.GetFileName(lastSavedPath)}";
        Debug.Log($"[BoidBenchmark] Exported CSV: {lastSavedPath}");
        isRunning = false;
    }

    IEnumerator MeasureAndWrite(StreamWriter writer, string sweepType, int count, BoidManager.SimMode mode, BoidManager.BehaviorMode behavior, int threads, int warm, int samples, string gpuName, string cpuName)
    {
        for (int w = 0; w < warm; w++)
            yield return null;

        List<float> frameTimesMs = new List<float>(samples);
        for (int s = 0; s < samples; s++)
        {
            yield return null;
            frameTimesMs.Add(Time.unscaledDeltaTime * 1000f);
        }

        frameTimesMs.Sort();
        float sum = 0f;
        for (int i = 0; i < frameTimesMs.Count; i++) sum += frameTimesMs[i];

        float avgMs = sum / frameTimesMs.Count;
        float minMs = frameTimesMs[0];
        float maxMs = frameTimesMs[frameTimesMs.Count - 1];
        float p95Ms = frameTimesMs[Mathf.Clamp((int)(frameTimesMs.Count * 0.95f), 0, frameTimesMs.Count - 1)];
        float avgFps = 1000f / Mathf.Max(avgMs, 0.0001f);

        writer.WriteLine(string.Format(
            CultureInfo.InvariantCulture,
            "{0},{1},{2},{3},{4},{5:F3},{6:F3},{7:F3},{8:F3},{9:F1},{10},{11}",
            sweepType, count, mode, behavior, threads, avgMs, minMs, maxMs, p95Ms, avgFps, gpuName, cpuName));
    }

    void OnGUI()
    {
        GUI.Box(new Rect(12, 160, 460, 48), statusText);
    }
}