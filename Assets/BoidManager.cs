using UnityEngine;
using System.Runtime.InteropServices;

public class BoidManager : MonoBehaviour
{
    public enum SimMode { GPUSpatialGrid, GPUTiled, GPUNaive, CPUSequential }
    public enum BehaviorMode { AirFlock, GroundHerd }

    [Header("References")]
    public ComputeShader computeShader;
    public Mesh birdMesh;
    public Material birdMaterial;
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

    [Header("Desktop Interaction")]
    public bool interactOnHover = true;
    public float hoverStrength = -25f;
    public float attractStrength = 48f;
    public float repelStrength = -68f;

    private GraphicsBuffer bufferA, bufferB, commandBuf;
    private GraphicsBuffer gridEntriesBuffer, cellStartBuffer, cellEndBuffer;
    private int naiveKernel, tiledKernel, hashKernel, sortKernel, clearKernel, rangeKernel, spatialKernel;
    private int paddedCount;
    private bool useAAsInput = true;
    private RenderParams renderParams;

    private Boid[] cpuBoids, cpuBoidsNext;
    private float cursorDepth = 25f;
    private Camera mainCam;
    private float smoothedDeltaTime;
    private GameObject terrainObj;

    private const int TOTAL_CELLS = 32 * 32 * 32;

    [StructLayout(LayoutKind.Sequential)]
    struct Boid
    {
        public Vector3 position; public float pad0;
        public Vector3 velocity; public float pad1;
    }

    void Start()
    {
        mainCam = Camera.main;
        if (birdMesh == null) birdMesh = CreateProceduralBirdMesh();
        BuildProceduralTerrain();

        naiveKernel = computeShader.FindKernel("CSNaive");
        tiledKernel = computeShader.FindKernel("CSTiled");
        hashKernel = computeShader.FindKernel("CSHashBoids");
        sortKernel = computeShader.FindKernel("CSBitonicSort");
        clearKernel = computeShader.FindKernel("CSClearCells");
        rangeKernel = computeShader.FindKernel("CSBuildCellRanges");
        spatialKernel = computeShader.FindKernel("CSSpatialGrid");

        int boidStride = Marshal.SizeOf<Boid>();
        bufferA = new GraphicsBuffer(GraphicsBuffer.Target.Structured, boidCount, boidStride);
        bufferB = new GraphicsBuffer(GraphicsBuffer.Target.Structured, boidCount, boidStride);

        paddedCount = Mathf.NextPowerOfTwo(boidCount);
        gridEntriesBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, paddedCount, sizeof(uint) * 2);
        cellStartBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, TOTAL_CELLS, sizeof(uint));
        cellEndBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, TOTAL_CELLS, sizeof(uint));

        cpuBoids = new Boid[boidCount];
        cpuBoidsNext = new Boid[boidCount];
        for (int i = 0; i < boidCount; i++)
        {
            cpuBoids[i].position = Random.insideUnitSphere * (boundsRadius * 0.75f);
            cpuBoids[i].velocity = Random.onUnitSphere * 4f;
        }
        bufferA.SetData(cpuBoids);
        bufferB.SetData(cpuBoids);

        commandBuf = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments, 1, GraphicsBuffer.IndirectDrawIndexedArgs.size);
        var args = new GraphicsBuffer.IndirectDrawIndexedArgs[1];
        args[0].indexCountPerInstance = birdMesh.GetIndexCount(0);
        args[0].instanceCount = (uint)boidCount;
        commandBuf.SetData(args);

        renderParams = new RenderParams(birdMaterial)
        {
            worldBounds = new Bounds(Vector3.zero, Vector3.one * (boundsRadius * 6f))
        };

        UpdateTerrainVisibility();
    }

    void Update()
    {
        smoothedDeltaTime += (Time.unscaledDeltaTime - smoothedDeltaTime) * 0.1f;

        if (Input.GetKeyDown(KeyCode.Tab))
        {
            CycleMode();
        }

        if (Input.GetKeyDown(KeyCode.G))
        {
            behaviorMode = (behaviorMode == BehaviorMode.AirFlock) ? BehaviorMode.GroundHerd : BehaviorMode.AirFlock;
            UpdateTerrainVisibility();
        }

        bool isGround = (behaviorMode == BehaviorMode.GroundHerd);

        // 3D Ray through mouse cursor
        cursorDepth = Mathf.Clamp(cursorDepth + Input.mouseScrollDelta.y * 2.5f, 5f, 75f);
        Ray cursorRay = mainCam.ScreenPointToRay(Input.mousePosition);
        Vector3 groundHit = RaycastProceduralTerrain(cursorRay);

        float targetStrength = interactOnHover ? hoverStrength : 0f;
        if (Input.GetMouseButton(0))
        {
            targetStrength = Input.GetKey(KeyCode.LeftShift) ? repelStrength : attractStrength;
        }

        if (cursorVisual != null)
        {
            cursorVisual.position = isGround ? (groundHit + Vector3.up * 0.4f) : cursorRay.GetPoint(cursorDepth);
            cursorVisual.gameObject.SetActive(isGround || Input.GetMouseButton(0));
        }

        float dt = Mathf.Min(Time.deltaTime, 0.05f);
        GraphicsBuffer renderBuffer;

        if (currentMode == SimMode.CPUSequential)
        {
            StepCPU(dt, cursorRay, groundHit, targetStrength, isGround);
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
            else
            {
                int kernel = (currentMode == SimMode.GPUTiled) ? tiledKernel : naiveKernel;
                computeShader.SetBuffer(kernel, "_BoidsIn", input);
                computeShader.SetBuffer(kernel, "_BoidsOut", output);
                computeShader.Dispatch(kernel, boidGroups, 1, 1);
            }

            renderBuffer = output;
            useAAsInput = !useAAsInput;
        }

        birdMaterial.SetFloat("_IsGroundMode", isGround ? 1f : 0f);
        birdMaterial.SetBuffer("_BoidsBuffer", renderBuffer);
        Graphics.RenderMeshIndirect(renderParams, birdMesh, commandBuf);
    }

    void UpdateTerrainVisibility()
    {
        if (terrainObj != null)
        {
            terrainObj.SetActive(behaviorMode == BehaviorMode.GroundHerd);
        }
    }

    // Exact 1:1 match with GetTerrainHeight in Boids.compute
    float GetTerrainHeight(float x, float z)
    {
        return -8.0f + 2.5f * Mathf.Sin(0.12f * x) * Mathf.Cos(0.12f * z) + 1.2f * Mathf.Sin(0.25f * x + 0.18f * z);
    }

    Vector3 GetTerrainNormal(float x, float z)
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

        Shader s = Shader.Find("Universal Render Pipeline/Lit");
        if (s == null) s = Shader.Find("Standard");
        Material mat = new Material(s);
        mat.color = new Color(0.18f, 0.25f, 0.20f);
        mr.sharedMaterial = mat;
    }

    void CycleMode()
    {
        SimMode prev = currentMode;
        currentMode = (SimMode)(((int)currentMode + 1) % 4);

        if (currentMode == SimMode.CPUSequential)
        {
            GraphicsBuffer latest = useAAsInput ? bufferA : bufferB;
            latest.GetData(cpuBoids);
        }
        else if (prev == SimMode.CPUSequential)
        {
            bufferA.SetData(cpuBoids);
            useAAsInput = true;
        }
    }

    void StepCPU(float dt, Ray cursorRay, Vector3 groundHit, float targetStrength, bool isGround)
    {
        float radSq = perceptionRadius * perceptionRadius;
        for (int i = 0; i < boidCount; i++)
        {
            Boid self = cpuBoids[i];
            Vector3 sep = Vector3.zero, ali = Vector3.zero, coh = Vector3.zero;
            int neighbors = 0;

            for (int j = 0; j < boidCount; j++)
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
                ali = (ali / neighbors) - self.velocity;
                coh = (coh / neighbors) - self.position;
                accel += sep * separationWeight + ali * alignmentWeight + coh * cohesionWeight;
            }

            if (!isGround)
            {
                float distCenter = self.position.magnitude;
                if (distCenter > boundsRadius)
                    accel += (-self.position / distCenter) * (distCenter - boundsRadius) * 2.5f;

                if (Mathf.Abs(targetStrength) > 0.01f)
                {
                    Vector3 toBoid = self.position - cursorRay.origin;
                    float proj = Mathf.Max(0f, Vector3.Dot(toBoid, cursorRay.direction));
                    Vector3 closestPoint = cursorRay.origin + cursorRay.direction * proj;
                    Vector3 toRay = closestPoint - self.position;
                    float distToRay = toRay.magnitude;
                    if (distToRay > 0.1f && distToRay < 14.0f)
                        accel += (toRay / distToRay) * targetStrength * (0.4f + 0.6f * (1f - distToRay / 14f));
                }

                self.velocity += accel * dt;
                float speed = self.velocity.magnitude;
                if (speed > maxSpeed) self.velocity = (self.velocity / speed) * maxSpeed;
                else if (speed < 1.5f && speed > 0.001f) self.velocity = (self.velocity / speed) * 1.5f;
                self.position += self.velocity * dt;
            }
            else
            {
                Vector3 normal = GetTerrainNormal(self.position.x, self.position.z);
                float groundY = GetTerrainHeight(self.position.x, self.position.z) + 0.25f;
                accel -= normal * Vector3.Dot(accel, normal);
                accel += new Vector3(normal.x, 0f, normal.z) * 5.0f;

                Vector2 xz = new Vector2(self.position.x, self.position.z);
                if (xz.magnitude > boundsRadius)
                {
                    Vector2 inward = -xz.normalized * (xz.magnitude - boundsRadius) * 3.0f;
                    accel.x += inward.x; accel.z += inward.y;
                }

                if (Mathf.Abs(targetStrength) > 0.01f)
                {
                    Vector3 toTarget = groundHit - self.position;
                    toTarget.y = 0f;
                    if (toTarget.magnitude > 0.1f && toTarget.magnitude < 14.0f)
                        accel += toTarget.normalized * targetStrength * (0.4f + 0.6f * (1f - toTarget.magnitude / 14f));
                }

                bool airborne = self.position.y > groundY + 0.08f;
                if (airborne) accel.y -= 32.0f;

                self.velocity += accel * dt;
                float speed = self.velocity.magnitude;
                if (speed > maxSpeed * 0.85f && !airborne) self.velocity = (self.velocity / speed) * (maxSpeed * 0.85f);
                else if (speed < 1.2f && speed > 0.001f) self.velocity = (self.velocity / speed) * 1.2f;
                self.position += self.velocity * dt;

                float newGroundY = GetTerrainHeight(self.position.x, self.position.z) + 0.25f;
                if (self.position.y <= newGroundY)
                {
                    self.position.y = newGroundY;
                    Vector3 n = GetTerrainNormal(self.position.x, self.position.z);
                    self.velocity -= n * Vector3.Dot(self.velocity, n);
                }
            }

            cpuBoidsNext[i] = self;
        }

        (cpuBoids, cpuBoidsNext) = (cpuBoidsNext, cpuBoids);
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
        float ms = smoothedDeltaTime * 1000f;
        float fps = 1f / Mathf.Max(smoothedDeltaTime, 0.0001f);
        GUI.Box(new Rect(12, 12, 355, 140),
            $"Compute [Tab]: {currentMode}\n" +
            $"Behavior [G]:  {behaviorMode}\n" +
            $"Boids: {boidCount} | FPS: {fps:F1} ({ms:F2} ms)\n\n" +
            "Hover: Part / Sheepdog | L-Click: Gather / Feed\n" +
            "Shift+L-Click: Scatter | R-Click + WASD: Fly");
    }

    void OnDestroy()
    {
        bufferA?.Release();
        bufferB?.Release();
        commandBuf?.Release();
        gridEntriesBuffer?.Release();
        cellStartBuffer?.Release();
        cellEndBuffer?.Release();
    }
}