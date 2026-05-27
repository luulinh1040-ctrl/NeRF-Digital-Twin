# NeRF Digital Twin - Unreal Engine 5

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Unreal](https://img.shields.io/badge/Unreal%20Engine-5.3+-purple.svg)](https://www.unrealengine.com/)
[![C++](https://img.shields.io/badge/C++-17-blue.svg)](https://isocpp.org/)

**Author:** Linh Luu  
**Focus:** Neural Radiance Fields (NeRF) Integration for Dynamic 3D Scene Reconstruction  
**Date:** December 2025

---

## Overview

A software pipeline that converts sparse 2D photographs into fully interactive, collidable 3D digital twins using Neural Radiance Fields and Unreal Engine 5's Nanite/Lumen rendering.

### Key Features

- 📷 **Sparse Image Input** - Reconstruct from photos or video frames
- 🧠 **Neural Rendering** - Real-time NeRF inference
- 🎮 **Interactive Mesh** - Physics collision from density field
- ⚡ **GPU Accelerated** - Optimized for RTX hardware
- 🏗️ **Blueprint Integration** - Designer-friendly workflow

---

## Pipeline Architecture

```
Images → Camera Poses → NeRF Training → Density Field → Mesh → Collision
   ↓          ↓              ↓             ↓           ↓        ↓
 Input      SfM/SLAM      50K iters    256³ Grid   Marching   UE5
                                                    Cubes    Physics
```

---

## Repository Structure

```
portfolio-linh-luu-unreal/
├── project/
│   ├── NeRFSceneReconstructor.h
│   └── NeRFSceneReconstructor.cpp
├── pipeline/
├── reconstruction/
├── documentation/
├── README.md
└── LICENSE
```

---

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PositionalEncodingDim` | 10 | Fourier feature dimensions |
| `HiddenLayerSize` | 256 | MLP width |
| `SamplesPerRay` | 64 | Coarse samples |
| `FineSamplesPerRay` | 128 | Hierarchical samples |
| `MarchingCubesResolution` | 256 | Mesh extraction grid |
| `DensityThreshold` | 50 | Isosurface level |

---

## Blueprint API

```cpp
// Start reconstruction
StartReconstruction(bool bAsync);

// Render novel view
RenderNovelView(FTransform ViewPose, UTexture2D*& OutImage);

// Extract collision mesh
ExtractMesh();
GenerateCollisionMesh();
```

---

## Events

| Event | Parameters |
|-------|------------|
| `OnProgressUpdate` | Iteration, PSNR, Loss |
| `OnMeshReady` | ProceduralMeshComponent |

---

## Performance Targets

| Metric | Target | Hardware |
|--------|--------|----------|
| Training | <5 min | RTX 4090 |
| Novel View | 60 FPS | RTX 3080+ |
| Mesh Extraction | <30 sec | Any GPU |

---

## Research Applications

- Photogrammetry enhancement
- Virtual production
- AR/VR scene capture
- Architectural visualization
- Digital heritage preservation

---

## License

MIT License - see [LICENSE](LICENSE)

---

**Linh Luu**  
Generative AI & Real-Time Graphics Research
