# Bird-Like-Objects-Parallel-Programming

A real-time Unity & HLSL Compute Shader flocking simulation benchmarking five parallel execution architectures across **3D Aerial Flocking (`AirFlock`)** and **2D Analytical Terrain Herding (`GroundHerd`)**.

## Compute Architectures Benchmarked
1. **`CPUSequential`** — Single-threaded $O(N^2)$ double-buffered baseline.
2. **`CPUParallel`** — Lock-free multi-threaded $O(N^2)$ CPU backend (`Parallel.For`, configurable $p = 1\text{–}16$ threads).
3. **`GPUNaive`** — Global VRAM $O(N^2)$ HLSL compute kernel.
4. **`GPUTiled`** — Shared-memory (`groupshared` LDS) tiled $O(N^2)$ kernel supporting configurable workgroup sizes (`32, 64, 128, 256, 512`).
5. **`GPUSpatialGrid`** — $32 \times 32 \times 32$ uniform spatial hash grid using a GPU Bitonic Sorting Network (`CSHashBoids` → `CSBitonicSort` → `CSClearCells` → `CSBuildCellRanges` → `CSSpatialGrid`).

All GPU tiers render directly from VRAM using `Graphics.RenderMeshIndirect` with zero per-frame CPU readbacks and register-evaluated analytical terrain physics.

# Running the release build
1. Download the latest Windows build from [**Releases**](https://github.com/CarsonAT/Bird-Like-Objects-Parallel-Programming/releases/latest) (`BoidsParallelSim-v1.0.0-Win64.zip`).
2. Extract the entire `.zip` folder (keep `BoidsParallelSim.exe` alongside `BoidsParallelSim_Data/` and the `.dll` files).
3. Double-click **`BoidsParallelSim.exe`**.
   > **Note:** Because the executable is unsigned, Windows Defender SmartScreen may show a warning on first launch—click **More info → Run anyway**.

---

## Interactive Controls (Release Build & Editor)
| Input | Action |
| :--- | :--- |
| **`Tab`** | Cycle compute backend (`GPUSpatialGrid` → `GPUTiled` → `GPUNaive` → `CPUParallel` → `CPUSequential`) |
| **`G`** | Toggle behavior mode between **3D AirFlock** and **2D GroundHerd** |
| **`B`** | Run automated 3-sweep CSV benchmark (`DatasetSize`, `CPUThreads`, `GPUGroupSize`) |
| **Mouse Hover** | Part the flock / sheepdog herding repulsion |
| **Left-Click (Hold)** | Gather / feed vortex attraction |
| **`Left Shift` + Left-Click** | Strong scatter impulse |
| **Right-Click + `WASD`** | Free-fly camera navigation |
| **`Alt + F4` / `Cmd + Q`** | Exit standalone build |

---

## Reproducing Benchmarks & Figures

### 1. Run the Automated Sweep
* Launch the standalone build (or Unity Play Mode), click the viewport, and press **`B`**.
* Wait ~45–60 seconds hands-off until the HUD reports `Done!`.
* Locate the exported CSV:
  * **Standalone Build:** `Builds/Benchmarks/boid_benchmarks_<timestamp>.csv`
  * **Unity Editor:** `Benchmarks/boid_benchmarks_<timestamp>.csv`

### 2. Generate Report Plots
Copy the CSV into `Benchmarks/` and run:
```bash
cd Benchmarks
pip install pandas matplotlib
python plot_benchmarks.py
