using UnityEngine;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

public class BoidManager : MonoBehaviour
{
    public enum SimMode { GPUSpatialGrid, GPUTiled, GPUNaive, CPUParallel, CPUSequential }
    public enum BehaviorMode { AirFlock, GroundHerd }

    [Header("References")]
    public ComputeShader computeShader;
    public Mesh birdMesh;
    public Material birdMaterial;
    public Material terrainMaterial; // Assign a URP Lit / Standard material in Inspector so Unity won't strip it
    public Transform cursorVisual;

    [Header("Flock Settings")]
    public SimMode currentMode = SimMode.GPUSpatialGrid;
    public BehaviorMode behaviorMode = BehaviorMode.AirFlock;
    public int boidCount = 8192;
    public float boundsRadius = 22f;
    public float perceptionRadius = 2.5f;
    public float separationWeight = 1.6f;
    public float alignmentWeight = 1.0f;
    public float cohesionWeight = 1.0f;
    public float maxSpeed = 8.5f;

    [Header("Thread Scaling Settings")]
    [Range(1, 32)] public int cpuThreadCount = 8;
    public int gpuGroupSize = 128; // Supported: 32, 64, 128, 256, 512

    [Header("Desktop Interaction")]
    public bool interactOnHover = true;
    public float hoverStrength = -25f;
    public float attractStrength = 48f;
    public float repelStrength = -68f;

    private static readonly int[] BoidPresets = { 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072 };
    private static readonly int[] CpuThreadPresets = { 1, 2, 4, 8, 16 };
    private static readonly int[] GpuGroupPresets = { 32, 64, 128, 256, 512 };

    private const int InteractiveMaxCpuSeq = 4096;
    private const int InteractiveMaxCpuPar = 8192;
    private const int TOTAL_CELLS = 32 * 32 * 32;

    private GraphicsBuffer bufferA, bufferB, commandBuf;
    private GraphicsBuffer gridEntriesBuffer, cellStartBuffer, cellEndBuffer;
    private int naiveKernel, hashKernel, sortKernel, clearKernel, rangeKernel, spatialKernel;
    private int tiledKernel32, tiledKernel64, tiledKernel128, tiledKernel256, tiledKernel512;
    private int paddedCount;
    private bool useAAsInput = true;
    private bool gpuSupported;
    private RenderParams renderParams;

    private Boid[] cpuBoids, cpuBoidsNext;
    private float cursorDepth = 25f;
    private Camera mainCam;
    private float smoothedDeltaTime = 0.016f;
    private GameObject terrainObj;
    private BoidBenchmarkRunner benchmarkRunner;

    private bool showHud = true;
    private Rect hudRect = new Rect(12, 12, 340, 290);
    private float uiScale = 1f;
    private string noticeText = "";
    private float noticeTimer = 0f;

    [StructLayout(LayoutKind.Sequential)]
    struct Boid
    {
        public Vector3 position; public float pad0;
        public Vector3 velocity; public float pad1;
    }

    void Start()
    {
        mainCam = Camera.main;
        benchmarkRunner = GetComponent<BoidBenchmarkRunner>();
        cpuThreadCount = Mathf.Clamp(cpuThreadCount, 1, Mathf.Max(1, SystemInfo.processorCount));

        if (birdMesh == null) birdMesh = CreateProceduralBirdMesh();
        BuildProceduralTerrain();

        gpuSupported = SystemInfo.supportsComputeShaders && computeShader != null;
        if (gpuSupported)
        {
            naiveKernel = computeShader.FindKernel("CSNaive");
            tiledKernel32 = computeShader.FindKernel("CSTiled_32");
            tiledKernel64 = computeShader.FindKernel("CSTiled_64");
            tiledKernel128 = computeShader.FindKernel("CSTiled_128");
            tiledKernel256 = computeShader.FindKernel("CSTiled");
            tiledKernel512 = computeShader.FindKernel("CSTiled_512");
            hashKernel = computeShader.FindKernel("CSHashBoids");
            sortKernel = computeShader.FindKernel("CSBitonicSort");
            clearKernel = computeShader.FindKernel("CSClearCells");
            rangeKernel = computeShader.FindKernel("CSBuildCellRanges");
            spatialKernel = computeShader.FindKernel("CSSpatialGrid");
        }
        else
        {
            currentMode = SimMode.CPUParallel;
            boidCount = Mathf.Min(boidCount, InteractiveMaxCpuPar);
            ShowNotice("Compute shaders unsupported; using CPUParallel.");
        }

        ReinitializeBoids(boidCount);
        UpdateTerrainVisibility();
    }

    void Update()
    {
        smoothedDeltaTime += (Time.unscaledDeltaTime - smoothedDeltaTime) * 0.1f;
        if (noticeTimer > 0f) noticeTimer -= Time.unscaledDeltaTime;

        bool benchmarkRunning = benchmarkRunner != null && benchmarkRunner.IsRunning;

        if (Input.GetKeyDown(KeyCode.Escape))
        {
            if (benchmarkRunning)
            {
                benchmarkRunner.CancelBenchmark();
                ShowNotice("Benchmark cancelled.");
            }
            else
            {
                QuitApplication();
            }
        }

        if (Input.GetKeyDown(KeyCode.H))
        {
            showHud = !showHud;
        }

        if (!benchmarkRunning)
        {
            if (Input.GetKeyDown(KeyCode.Tab)) CycleModeInteractive();

            if (Input.GetKeyDown(KeyCode.G)) ToggleBehaviorMode();

            if (Input.GetKeyDown(KeyCode.R))
            {
                ReinitializeBoids(boidCount);
                ShowNotice("Respawned boids.");
            }

            if (Input.GetKeyDown(KeyCode.RightBracket) || Input.GetKeyDown(KeyCode.Equals))
                StepBoidCount(+1);
            else if (Input.GetKeyDown(KeyCode.LeftBracket) || Input.GetKeyDown(KeyCode.Minus))
                StepBoidCount(-1);
        }

        bool isGround = (behaviorMode == BehaviorMode.GroundHerd);

        uiScale = Mathf.Clamp(Screen.height / 1080f, 0.85f, 1.5f);
        Vector2 guiMouse = new Vector2(Input.mousePosition.x / uiScale, (Screen.height - Input.mousePosition.y) / uiScale);
        bool pointerOverHud = showHud && hudRect.Contains(guiMouse);

        if (!pointerOverHud)
        {
            cursorDepth = Mathf.Clamp(cursorDepth + Input.mouseScrollDelta.y * 2.5f, 5f, 75f);
        }

        Ray cursorRay = mainCam.ScreenPointToRay(Input.mousePosition);
        Vector3 groundHit = RaycastProceduralTerrain(cursorRay);

        float targetStrength = (!pointerOverHud && interactOnHover) ? hoverStrength : 0f;
        if (!pointerOverHud && Input.GetMouseButton(0))
        {
            targetStrength = Input.GetKey(KeyCode.LeftShift) ? repelStrength : attractStrength;
        }

        if (cursorVisual != null)
        {
            cursorVisual.position = isGround ? (groundHit + Vector3.up * 0.4f) : cursorRay.GetPoint(cursorDepth);
            cursorVisual.gameObject.SetActive(!pointerOverHud && (isGround || Input.GetMouseButton(0)));
        }

        float dt = Mathf.Min(Time.deltaTime, 0.05f);
        GraphicsBuffer renderBuffer;

        if (IsCpuMode(currentMode) || !gpuSupported)
        {
            if (currentMode == SimMode.CPUParallel)
                StepCPUParallel(dt, cursorRay, groundHit, targetStrength, isGround, cpuThreadCount);
            else
                StepCPUSequential(dt, cursorRay, groundHit, targetStrength, isGround);

            bufferA.SetData(cpuBoids);
            renderBuffer = bufferA;
        }
        else
        {
            GraphicsBuffer input = useAAsInput ? bufferA : bufferB;
            GraphicsBuffer output = useAAsInput ? bufferB : bufferA;
            float cellSize = Mathf.Max(perceptionRadius, 0.5f);

            computeShader.SetInt("_BoidCount", boidCount);
            computeShader.SetInt("_PaddedCount", paddedCount);
            computeShader.SetInt("_IsGroundMode", isGround ? 1 : 0);
            computeShader.SetFloat("_DeltaTime", dt);
            computeShader.SetFloat("_PerceptionRadius", perceptionRadius);
            computeShader.SetFloat("_CellSize", cellSize);
            computeShader.SetFloat("_SeparationWeight", separationWeight);
            computeShader.SetFloat("_AlignmentWeight", alignmentWeight);
            computeShader.SetFloat("_CohesionWeight", cohesionWeight);
            computeShader.SetFloat("_MaxSpeed", maxSpeed);
            computeShader.SetFloat("_BoundsRadius", boundsRadius);
            computeShader.SetVector("_RayOrigin", cursorRay.origin);
            computeShader.SetVector("_RayDir", cursorRay.direction);
            computeShader.SetVector("_GroundTargetPos", groundHit);
            computeShader.SetFloat("_TargetStrength", targetStrength);

            int boidGroups = Mathf.CeilToInt(boidCount / 256f);

            if (currentMode == SimMode.GPUSpatialGrid)
            {
                int paddedGroups = Mathf.CeilToInt(paddedCount / 256f);
                int cellGroups = TOTAL_CELLS / 256;

                computeShader.SetBuffer(hashKernel, "_BoidsIn", input);
                computeShader.SetBuffer(hashKernel, "_GridEntries", gridEntriesBuffer);
                computeShader.Dispatch(hashKernel, paddedGroups, 1, 1);

                computeShader.SetBuffer(sortKernel, "_GridEntries", gridEntriesBuffer);
                for (int blockSize = 2; blockSize <= paddedCount; blockSize <<= 1)
                {
                    computeShader.SetInt("_BlockSize", blockSize);
                    for (int subBlockSize = blockSize >> 1; subBlockSize > 0; subBlockSize >>= 1)
                    {
                        computeShader.SetInt("_SubBlockSize", subBlockSize);
                        computeShader.Dispatch(sortKernel, paddedGroups, 1, 1);
                    }
                }

                computeShader.SetBuffer(clearKernel, "_CellStart", cellStartBuffer);
                computeShader.SetBuffer(clearKernel, "_CellEnd", cellEndBuffer);
                computeShader.Dispatch(clearKernel, cellGroups, 1, 1);

                computeShader.SetBuffer(rangeKernel, "_GridEntries", gridEntriesBuffer);
                computeShader.SetBuffer(rangeKernel, "_CellStart", cellStartBuffer);
                computeShader.SetBuffer(rangeKernel, "_CellEnd", cellEndBuffer);
                computeShader.Dispatch(rangeKernel, boidGroups, 1, 1);

                computeShader.SetBuffer(spatialKernel, "_BoidsIn", input);
                computeShader.SetBuffer(spatialKernel, "_BoidsOut", output);
                computeShader.SetBuffer(spatialKernel, "_GridEntries", gridEntriesBuffer);
                computeShader.SetBuffer(spatialKernel, "_CellStart", cellStartBuffer);
                computeShader.SetBuffer(spatialKernel, "_CellEnd", cellEndBuffer);
                computeShader.Dispatch(spatialKernel, boidGroups, 1, 1);
            }
            else if (currentMode == SimMode.GPUTiled)
            {
                int kernel = GetTiledKernel(gpuGroupSize, out int effectiveGroupSize);
                int tiledGroups = Mathf.CeilToInt(boidCount / (float)effectiveGroupSize);
                computeShader.SetBuffer(kernel, "_BoidsIn", input);
                computeShader.SetBuffer(kernel, "_BoidsOut", output);
                computeShader.Dispatch(kernel, tiledGroups, 1, 1);
            }
            else
            {
                computeShader.SetBuffer(naiveKernel, "_BoidsIn", input);
                computeShader.SetBuffer(naiveKernel, "_BoidsOut", output);
                computeShader.Dispatch(naiveKernel, boidGroups, 1, 1);
            }

            renderBuffer = output;
            useAAsInput = !useAAsInput;
        }

        birdMaterial.SetFloat("_IsGroundMode", isGround ? 1f : 0f);
        birdMaterial.SetBuffer("_BoidsBuffer", renderBuffer);
        Graphics.RenderMeshIndirect(renderParams, birdMesh, commandBuf);
    }

    int GetTiledKernel(int requestedSize, out int effectiveSize)
    {
        switch (requestedSize)
        {
            case 32:  effectiveSize = 32;  return tiledKernel32;
            case 64:  effectiveSize = 64;  return tiledKernel64;
            case 128: effectiveSize = 128; return tiledKernel128;
            case 512: effectiveSize = 512; return tiledKernel512;
            default:  effectiveSize = 256; return tiledKernel256;
        }
    }

    bool IsCpuMode(SimMode mode)
    {
        return mode == SimMode.CPUSequential || mode == SimMode.CPUParallel;
    }

    void ShowNotice(string msg, float seconds = 3.0f)
    {
        noticeText = msg;
        noticeTimer = seconds;
    }

    int GetSafeMaxBoidsForMode(SimMode mode)
    {
        if (mode == SimMode.CPUSequential) return InteractiveMaxCpuSeq;
        if (mode == SimMode.CPUParallel) return InteractiveMaxCpuPar;
        return BoidPresets[BoidPresets.Length - 1];
    }

    void SwitchModeInteractive(SimMode next)
    {
        if (!gpuSupported && !IsCpuMode(next))
        {
            ShowNotice("GPU compute shaders unavailable on this device.");
            return;
        }

        int safeMax = GetSafeMaxBoidsForMode(next);
        if (boidCount > safeMax)
        {
            ReinitializeBoids(safeMax);
            ShowNotice($"Capped to {safeMax:N0} boids for {next} to prevent freeze.");
        }
        SetModes(next, behaviorMode);
    }

    void CycleModeInteractive()
    {
        SimMode next = (SimMode)(((int)currentMode + 1) % 5);
        if (!gpuSupported)
        {
            next = (currentMode == SimMode.CPUParallel) ? SimMode.CPUSequential : SimMode.CPUParallel;
        }
        SwitchModeInteractive(next);
    }

    void ToggleBehaviorMode()
    {
        behaviorMode = (behaviorMode == BehaviorMode.AirFlock) ? BehaviorMode.GroundHerd : BehaviorMode.AirFlock;
        UpdateTerrainVisibility();
    }

    void StepBoidCount(int delta)
    {
        int idx = 0;
        for (int i = 0; i < BoidPresets.Length; i++)
        {
            if (BoidPresets[i] <= boidCount) idx = i;
        }
        int nextIdx = Mathf.Clamp(idx + delta, 0, BoidPresets.Length - 1);
        int requested = BoidPresets[nextIdx];
        int safeMax = GetSafeMaxBoidsForMode(currentMode);

        if (requested > safeMax)
        {
            ShowNotice($"Max interactive count for {currentMode} is {safeMax:N0}.");
            return;
        }

        if (requested != boidCount) ReinitializeBoids(requested);
    }

    public void ReinitializeBoids(int newCount)
    {
        ReleaseBuffers();

        boidCount = Mathf.Max(64, newCount);
        int boidStride = Marshal.SizeOf<Boid>();
        bufferA = new GraphicsBuffer(GraphicsBuffer.Target.Structured, boidCount, boidStride);
        bufferB = new GraphicsBuffer(GraphicsBuffer.Target.Structured, boidCount, boidStride);

        paddedCount = Mathf.NextPowerOfTwo(boidCount);
        gridEntriesBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, paddedCount, sizeof(uint) * 2);
        cellStartBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, TOTAL_CELLS, sizeof(uint));
        cellEndBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, TOTAL_CELLS, sizeof(uint));

        cpuBoids = new Boid[boidCount];
        cpuBoidsNext = new Boid[boidCount];
        bool isGround = (behaviorMode == BehaviorMode.GroundHerd);

        for (int i = 0; i < boidCount; i++)
        {
            Vector3 pos = Random.insideUnitSphere * (boundsRadius * 0.75f);
            if (isGround) pos.y = GetTerrainHeight(pos.x, pos.z) + 0.25f;
            cpuBoids[i].position = pos;
            cpuBoids[i].velocity = Random.onUnitSphere * 4f;
        }

        bufferA.SetData(cpuBoids);
        bufferB.SetData(cpuBoids);
        useAAsInput = true;

        commandBuf = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments, 1, GraphicsBuffer.IndirectDrawIndexedArgs.size);
        var args = new GraphicsBuffer.IndirectDrawIndexedArgs[1];
        args[0].indexCountPerInstance = birdMesh.GetIndexCount(0);
        args[0].instanceCount = (uint)boidCount;
        commandBuf.SetData(args);

        renderParams = new RenderParams(birdMaterial)
        {
            worldBounds = new Bounds(Vector3.zero, Vector3.one * (boundsRadius * 6f))
        };
    }

    public void SetModes(SimMode simMode, BehaviorMode newBehavior)
    {
        SimMode prev = currentMode;
        currentMode = simMode;
        behaviorMode = newBehavior;
        UpdateTerrainVisibility();

        if (IsCpuMode(currentMode) && !IsCpuMode(prev))
        {
            GraphicsBuffer latest = useAAsInput ? bufferA : bufferB;
            latest.GetData(cpuBoids);
        }
        else if (IsCpuMode(prev) && !IsCpuMode(currentMode))
        {
            bufferA.SetData(cpuBoids);
            useAAsInput = true;
        }
    }

    void UpdateTerrainVisibility()
    {
        if (terrainObj != null)
        {
            terrainObj.SetActive(behaviorMode == BehaviorMode.GroundHerd);
        }
    }

    static float GetTerrainHeight(float x, float z)
    {
        return -8.0f + 2.5f * Mathf.Sin(0.12f * x) * Mathf.Cos(0.12f * z) + 1.2f * Mathf.Sin(0.25f * x + 0.18f * z);
    }

    static Vector3 GetTerrainNormal(float x, float z)
    {
        float eps = 0.25f;
        float hL = GetTerrainHeight(x - eps, z);
        float hR = GetTerrainHeight(x + eps, z);
        float hD = GetTerrainHeight(x, z - eps);
        float hU = GetTerrainHeight(x, z + eps);
        return new Vector3(hL - hR, 2.0f * eps, hD - hU).normalized;
    }

    Vector3 RaycastProceduralTerrain(Ray ray)
    {
        float t = 1f;
        for (int i = 0; i < 160; i++)
        {
            Vector3 p = ray.GetPoint(t);
            if (p.y <= GetTerrainHeight(p.x, p.z))
            {
                float lo = t - 0.75f, hi = t;
                for (int b = 0; b < 6; b++)
                {
                    float mid = (lo + hi) * 0.5f;
                    Vector3 mp = ray.GetPoint(mid);
                    if (mp.y <= GetTerrainHeight(mp.x, mp.z)) hi = mid;
                    else lo = mid;
                }
                Vector3 hit = ray.GetPoint((lo + hi) * 0.5f);
                hit.y = GetTerrainHeight(hit.x, hit.z);
                return hit;
            }
            t += 0.75f;
        }
        return new Vector3(0f, GetTerrainHeight(0f, 0f), 0f);
    }

    void BuildProceduralTerrain()
    {
        terrainObj = new GameObject("ProceduralTerrain");
        MeshFilter mf = terrainObj.AddComponent<MeshFilter>();
        MeshRenderer mr = terrainObj.AddComponent<MeshRenderer>();

        int res = 80;
        float size = boundsRadius * 2.6f;
        float half = size * 0.5f;

        Vector3[] verts = new Vector3[(res + 1) * (res + 1)];
        int[] tris = new int[res * res * 6];

        for (int z = 0; z <= res; z++)
        {
            for (int x = 0; x <= res; x++)
            {
                float wx = -half + (x / (float)res) * size;
                float wz = -half + (z / (float)res) * size;
                verts[z * (res + 1) + x] = new Vector3(wx, GetTerrainHeight(wx, wz), wz);
            }
        }

        int ti = 0;
        for (int z = 0; z < res; z++)
        {
            for (int x = 0; x < res; x++)
            {
                int i0 = z * (res + 1) + x;
                int i1 = i0 + 1;
                int i2 = i0 + (res + 1);
                int i3 = i2 + 1;
                tris[ti++] = i0; tris[ti++] = i2; tris[ti++] = i1;
                tris[ti++] = i1; tris[ti++] = i2; tris[ti++] = i3;
            }
        }

        Mesh m = new Mesh { name = "RollingHills" };
        m.vertices = verts;
        m.triangles = tris;
        m.RecalculateNormals();
        mf.sharedMesh = m;

        if (terrainMaterial != null)
        {
            mr.sharedMaterial = terrainMaterial;
        }
        else
        {
            Shader s = Shader.Find("Universal Render Pipeline/Lit")
                    ?? Shader.Find("Standard")
                    ?? Shader.Find("Sprites/Default");
            Material mat = new Material(s) { color = new Color(0.18f, 0.25f, 0.20f) };
            mr.sharedMaterial = mat;
        }
    }

    void StepCPUSequential(float dt, Ray cursorRay, Vector3 groundHit, float targetStrength, bool isGround)
    {
        float radSq = perceptionRadius * perceptionRadius;
        for (int i = 0; i < boidCount; i++)
        {
            ComputeSingleBoidCPU(i, radSq, dt, cursorRay, groundHit, targetStrength, isGround);
        }
        (cpuBoids, cpuBoidsNext) = (cpuBoidsNext, cpuBoids);
    }

    void StepCPUParallel(float dt, Ray cursorRay, Vector3 groundHit, float targetStrength, bool isGround, int threads)
    {
        float radSq = perceptionRadius * perceptionRadius;
        var opts = new ParallelOptions { MaxDegreeOfParallelism = Mathf.Max(1, threads) };

        Parallel.For(0, boidCount, opts, i =>
        {
            ComputeSingleBoidCPU(i, radSq, dt, cursorRay, groundHit, targetStrength, isGround);
        });

        (cpuBoids, cpuBoidsNext) = (cpuBoidsNext, cpuBoids);
    }

    void ComputeSingleBoidCPU(int i, float radSq, float dt, Ray cursorRay, Vector3 groundHit, float targetStrength, bool isGround)
    {
        Boid self = cpuBoids[i];
        Vector3 sep = Vector3.zero, ali = Vector3.zero, coh = Vector3.zero;
        int neighbors = 0;
        int n = boidCount;

        for (int j = 0; j < n; j++)
        {
            if (i == j) continue;
            Vector3 diff = self.position - cpuBoids[j].position;
            float distSq = diff.sqrMagnitude;
            if (distSq > 0.0001f && distSq < radSq)
            {
                sep += diff / distSq;
                ali += cpuBoids[j].velocity;
                coh += cpuBoids[j].position;
                neighbors++;
            }
        }

        Vector3 accel = Vector3.zero;
        if (neighbors > 0)
        {
            float invNeighbors = 1f / neighbors;
            ali = (ali * invNeighbors) - self.velocity;
            coh = (coh * invNeighbors) - self.position;
            accel += sep * separationWeight + ali * alignmentWeight + coh * cohesionWeight;
        }

        float boundsRadiusSq = boundsRadius * boundsRadius;
        const float cursorRadius = 14.0f;
        const float cursorRadiusSq = cursorRadius * cursorRadius;
        const float invCursorRadius = 1.0f / cursorRadius;

        if (!isGround)
        {
            float distCenterSq = self.position.sqrMagnitude;
            if (distCenterSq > boundsRadiusSq)
            {
                float distCenter = Mathf.Sqrt(distCenterSq);
                accel += (-self.position / distCenter) * (distCenter - boundsRadius) * 2.5f;
            }

            if (Mathf.Abs(targetStrength) > 0.01f)
            {
                Vector3 toBoid = self.position - cursorRay.origin;
                float proj = Mathf.Max(0f, Vector3.Dot(toBoid, cursorRay.direction));
                Vector3 closestPoint = cursorRay.origin + cursorRay.direction * proj;
                Vector3 toRay = closestPoint - self.position;
                float distToRaySq = toRay.sqrMagnitude;
                if (distToRaySq > 0.01f && distToRaySq < cursorRadiusSq)
                {
                    float distToRay = Mathf.Sqrt(distToRaySq);
                    accel += (toRay / distToRay) * targetStrength * (0.4f + 0.6f * (1f - distToRay * invCursorRadius));
                }
            }

            self.velocity += accel * dt;
            float speedSq = self.velocity.sqrMagnitude;
            if (speedSq > maxSpeed * maxSpeed)
            {
                self.velocity *= maxSpeed / Mathf.Sqrt(speedSq);
            }
            else if (speedSq < 2.25f && speedSq > 0.000001f)
            {
                self.velocity *= 1.5f / Mathf.Sqrt(speedSq);
            }
            self.position += self.velocity * dt;
        }
        else
        {
            Vector3 normal = GetTerrainNormal(self.position.x, self.position.z);
            float groundY = GetTerrainHeight(self.position.x, self.position.z) + 0.25f;
            accel -= normal * Vector3.Dot(accel, normal);
            accel += new Vector3(normal.x, 0f, normal.z) * 5.0f;

            float xzDistSq = self.position.x * self.position.x + self.position.z * self.position.z;
            if (xzDistSq > boundsRadiusSq)
            {
                float xzDist = Mathf.Sqrt(xzDistSq);
                float push = -(xzDist - boundsRadius) * 3.0f / xzDist;
                accel.x += self.position.x * push;
                accel.z += self.position.z * push;
            }

            if (Mathf.Abs(targetStrength) > 0.01f)
            {
                Vector3 toTarget = groundHit - self.position;
                toTarget.y = 0f;
                float distToTargetSq = toTarget.sqrMagnitude;
                if (distToTargetSq > 0.01f && distToTargetSq < cursorRadiusSq)
                {
                    float distToTarget = Mathf.Sqrt(distToTargetSq);
                    accel += (toTarget / distToTarget) * targetStrength * (0.4f + 0.6f * (1f - distToTarget * invCursorRadius));
                }
            }

            bool airborne = self.position.y > groundY + 0.08f;
            if (airborne) accel.y -= 32.0f;

            self.velocity += accel * dt;
            float speedSq = self.velocity.sqrMagnitude;
            float groundMaxSpeed = maxSpeed * 0.85f;
            if (!airborne && speedSq > groundMaxSpeed * groundMaxSpeed)
            {
                self.velocity *= groundMaxSpeed / Mathf.Sqrt(speedSq);
            }
            else if (speedSq < 1.44f && speedSq > 0.000001f)
            {
                self.velocity *= 1.2f / Mathf.Sqrt(speedSq);
            }
            self.position += self.velocity * dt;

            float newGroundY = GetTerrainHeight(self.position.x, self.position.z) + 0.25f;
            if (self.position.y <= newGroundY)
            {
                self.position.y = newGroundY;
                Vector3 nrm = GetTerrainNormal(self.position.x, self.position.z);
                self.velocity -= nrm * Vector3.Dot(self.velocity, nrm);
            }
        }

        cpuBoidsNext[i] = self;
    }

    Mesh CreateProceduralBirdMesh()
    {
        Mesh mesh = new Mesh { name = "ProceduralBird" };
        mesh.vertices = new Vector3[]
        {
            new Vector3( 0.0f,  0.0f,  0.6f),
            new Vector3( 0.0f,  0.12f, -0.1f),
            new Vector3( 0.0f, -0.08f, -0.1f),
            new Vector3(-1.1f,  0.05f, -0.25f),
            new Vector3( 1.1f,  0.05f, -0.25f),
            new Vector3( 0.0f,  0.04f, -0.55f)
        };
        mesh.triangles = new int[]
        {
            0, 1, 3,  0, 4, 1,
            0, 3, 2,  0, 2, 4,
            1, 5, 3,  1, 4, 5,
            2, 3, 5,  2, 5, 4
        };
        mesh.RecalculateNormals();
        return mesh;
    }

    void OnGUI()
    {
        if (!showHud) return;

        Matrix4x4 prevMatrix = GUI.matrix;
        GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity, new Vector3(uiScale, uiScale, 1f));

        float ms = smoothedDeltaTime * 1000f;
        float fps = 1f / Mathf.Max(smoothedDeltaTime, 0.0001f);
        bool benchmarkRunning = benchmarkRunner != null && benchmarkRunner.IsRunning;

        string threadInfo = currentMode == SimMode.CPUParallel ? $" ({cpuThreadCount}T)" :
                            currentMode == SimMode.GPUTiled ? $" (Grp {gpuGroupSize})" : "";

        float panelHeight = 250f;
        if (currentMode == SimMode.CPUParallel || currentMode == SimMode.GPUTiled) panelHeight += 30f;
        if (benchmarkRunner != null) panelHeight += 52f;
        if (noticeTimer > 0f) panelHeight += 22f;

        hudRect = new Rect(12, 12, 355, panelHeight);
        GUI.Box(hudRect, "");

        GUILayout.BeginArea(new Rect(hudRect.x + 10, hudRect.y + 8, hudRect.width - 20, hudRect.height - 16));

        GUILayout.Label($"<b>Boids Parallel Sim</b>   |   <b>{fps:F1} FPS</b> ({ms:F2} ms)");
        GUILayout.Label($"Mode: <b>{currentMode}{threadInfo}</b>   |   <b>{behaviorMode}</b>");

        GUI.enabled = !benchmarkRunning;

        // Compute Mode & Behavior buttons
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Next Mode [Tab]")) CycleModeInteractive();
        if (GUILayout.Button("Air / Ground [G]")) ToggleBehaviorMode();
        GUILayout.EndHorizontal();

        // Boid count controls
        GUILayout.BeginHorizontal();
        GUILayout.Label($"Boids: {boidCount:N0}", GUILayout.Width(115));
        if (GUILayout.Button("- [/2]", GUILayout.Width(60))) StepBoidCount(-1);
        if (GUILayout.Button("+ [x2]", GUILayout.Width(60))) StepBoidCount(+1);
        if (GUILayout.Button("Respawn [R]")) ReinitializeBoids(boidCount);
        GUILayout.EndHorizontal();

        // Context-specific scaling buttons
        if (currentMode == SimMode.CPUParallel)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label("Threads:", GUILayout.Width(60));
            foreach (int p in CpuThreadPresets)
            {
                string lbl = (cpuThreadCount == p) ? $"[{p}]" : $"{p}";
                if (GUILayout.Button(lbl)) cpuThreadCount = p;
            }
            GUILayout.EndHorizontal();
        }
        else if (currentMode == SimMode.GPUTiled)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label("Group:", GUILayout.Width(50));
            foreach (int g in GpuGroupPresets)
            {
                string lbl = (gpuGroupSize == g) ? $"[{g}]" : $"{g}";
                if (GUILayout.Button(lbl)) gpuGroupSize = g;
            }
            GUILayout.EndHorizontal();
        }

        // Toggles + Quit
        GUILayout.BeginHorizontal();
        interactOnHover = GUILayout.Toggle(interactOnHover, "Hover Interact");
        if (GUILayout.Button("Hide [H]", GUILayout.Width(70))) showHud = false;
        if (GUILayout.Button("Quit [Esc]", GUILayout.Width(75))) QuitApplication();
        GUILayout.EndHorizontal();

        GUI.enabled = true;

        // Benchmark section (unified so it never overlaps)
        if (benchmarkRunner != null)
        {
            GUILayout.Space(4);
            GUILayout.BeginHorizontal();
            if (!benchmarkRunning)
            {
                if (GUILayout.Button("Run Full Benchmark [B]")) benchmarkRunner.StartBenchmark();
            }
            else
            {
                if (GUILayout.Button("Cancel Benchmark [Esc]")) benchmarkRunner.CancelBenchmark();
            }
            GUILayout.EndHorizontal();
            GUILayout.Label(benchmarkRunner.StatusText);
        }

        if (noticeTimer > 0f)
        {
            GUILayout.Label($"<i>{noticeText}</i>");
        }

        GUILayout.Space(4);
        GUILayout.Label("<size=11>L-Click: Attract | Shift+L-Click: Scatter | R-Click+WASD: Fly</size>");

        GUILayout.EndArea();
        GUI.matrix = prevMatrix;
    }

    void QuitApplication()
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }

    void ReleaseBuffers()
    {
        bufferA?.Release();
        bufferB?.Release();
        commandBuf?.Release();
        gridEntriesBuffer?.Release();
        cellStartBuffer?.Release();
        cellEndBuffer?.Release();
    }

    void OnDestroy()
    {
        ReleaseBuffers();
    }
}