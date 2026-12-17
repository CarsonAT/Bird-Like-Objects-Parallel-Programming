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

    public bool IsRunning => isRunning;
    public string StatusText => statusText;

    private BoidManager manager;
    private bool isRunning;
    private bool cancelRequested;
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
            StartBenchmark();
        }
    }

    public void StartBenchmark()
    {
        if (!isRunning)
        {
            cancelRequested = false;
            StartCoroutine(RunFullBenchmark());
        }
    }

    public void CancelBenchmark()
    {
        if (isRunning)
        {
            cancelRequested = true;
            statusText = "Cancelling benchmark...";
        }
    }

    string ResolveBenchmarkFolder()
    {
        string preferred = Path.Combine(Directory.GetParent(Application.dataPath).FullName, "Benchmarks");
        try
        {
            Directory.CreateDirectory(preferred);
            string probe = Path.Combine(preferred, ".write_test");
            File.WriteAllText(probe, "");
            File.Delete(probe);
            return preferred;
        }
        catch
        {
            string fallback = Path.Combine(Application.persistentDataPath, "Benchmarks");
            Directory.CreateDirectory(fallback);
            return fallback;
        }
    }

    IEnumerator RunFullBenchmark()
    {
        isRunning = true;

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

        string folder = ResolveBenchmarkFolder();
        string timestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
        lastSavedPath = Path.Combine(folder, $"boid_benchmarks_{timestamp}.csv");

        string gpuName = SystemInfo.graphicsDeviceName.Replace(",", "");
        string cpuName = SystemInfo.processorType.Replace(",", "");
        var behaviors = new[] { BoidManager.BehaviorMode.AirFlock, BoidManager.BehaviorMode.GroundHerd };

        using (StreamWriter writer = new StreamWriter(lastSavedPath))
        {
            writer.WriteLine("SweepType,BoidCount,ComputeMode,BehaviorMode,Threads,AvgMs,MinMs,MaxMs,P95Ms,AvgFPS,GPU,CPU");

            // SWEEP 1: DATASET SIZE SCALING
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
                if (cancelRequested) break;
                foreach (int count in testCounts)
                {
                    if (cancelRequested) break;
                    manager.behaviorMode = behavior;
                    manager.ReinitializeBoids(count);

                    foreach (var mode in modes)
                    {
                        if (cancelRequested) break;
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

            // SWEEP 2: CPU STRONG SCALING
            foreach (var behavior in behaviors)
            {
                if (cancelRequested) break;
                manager.behaviorMode = behavior;
                manager.ReinitializeBoids(cpuThreadSweepBoidCount);

                manager.SetModes(BoidManager.SimMode.CPUSequential, behavior);
                statusText = $"[2/3 CPU] {behavior} | CPUSequential (1T) | N={cpuThreadSweepBoidCount}";
                yield return StartCoroutine(MeasureAndWrite(writer, "CPUThreads", cpuThreadSweepBoidCount, BoidManager.SimMode.CPUSequential, behavior, 1, 5, cpuSampleFrames, gpuName, cpuName));

                foreach (int p in cpuThreadCounts)
                {
                    if (cancelRequested) break;
                    manager.cpuThreadCount = p;
                    manager.SetModes(BoidManager.SimMode.CPUParallel, behavior);
                    statusText = $"[2/3 CPU] {behavior} | CPUParallel ({p}T) | N={cpuThreadSweepBoidCount}";
                    yield return StartCoroutine(MeasureAndWrite(writer, "CPUThreads", cpuThreadSweepBoidCount, BoidManager.SimMode.CPUParallel, behavior, p, 5, cpuSampleFrames, gpuName, cpuName));
                }
            }

            // SWEEP 3: GPU WORKGROUP SIZE SCALING
            foreach (var behavior in behaviors)
            {
                if (cancelRequested) break;
                manager.behaviorMode = behavior;
                manager.ReinitializeBoids(gpuGroupSweepBoidCount);

                foreach (int grp in gpuGroupSizes)
                {
                    if (cancelRequested) break;
                    manager.gpuGroupSize = grp;
                    manager.SetModes(BoidManager.SimMode.GPUTiled, behavior);
                    statusText = $"[3/3 GPU] {behavior} | GPUTiled (Grp {grp}) | N={gpuGroupSweepBoidCount}";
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

        if (cancelRequested)
        {
            statusText = "Cancelled (partial CSV saved).";
        }
        else
        {
            statusText = $"Saved: {Path.GetFileName(lastSavedPath)}";
            Debug.Log($"[BoidBenchmark] Exported CSV: {lastSavedPath}");
        }

        isRunning = false;
        cancelRequested = false;
    }

    IEnumerator MeasureAndWrite(StreamWriter writer, string sweepType, int count, BoidManager.SimMode mode, BoidManager.BehaviorMode behavior, int threads, int warm, int samples, string gpuName, string cpuName)
    {
        for (int w = 0; w < warm; w++)
        {
            if (cancelRequested) yield break;
            yield return null;
        }

        List<float> frameTimesMs = new List<float>(samples);
        for (int s = 0; s < samples; s++)
        {
            if (cancelRequested) yield break;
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
        writer.Flush();
    }
}