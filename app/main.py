import time
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from .models import FloorplanJobCreated, FloorplanJobRequest
from .pipeline import create_and_run_job, get_job

# Optional .env loading (e.g. COLMAP_BIN)
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

app = FastAPI(title="Floorplan 3D Service", version="0.1.0")


def _resolve_pointcloud_path(job: dict, source: str = "auto") -> Path | None:
    artifacts = (job.get("result") or {}).get("artifacts") or {}
    colmap_dir = artifacts.get("colmap_dir")
    open3d_dir = artifacts.get("open3d_dir")
    if not colmap_dir:
        return None

    mapping = {
        "fused": Path(colmap_dir) / "dense" / "fused.ply",
        "sparse": Path(colmap_dir) / "sparse_points.ply",
        "plane": Path(open3d_dir) / "plane_inliers.ply" if open3d_dir else None,
    }

    if source in mapping and mapping[source] is not None:
        return mapping[source] if mapping[source].exists() else None

    candidates = [mapping["fused"], mapping["sparse"]]
    if mapping["plane"] is not None:
        candidates.append(mapping["plane"])

    for p in candidates:
        if p.exists():
            return p
    return None


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/jobs/floorplan", response_model=FloorplanJobCreated)
async def create_floorplan_job(request: FloorplanJobRequest) -> FloorplanJobCreated:
    start = time.perf_counter()
    job_id = create_and_run_job(
        video_url=str(request.videoUrl),
        fps=request.fps,
        estimate_dimensions=request.estimateDimensions,
    )
    elapsed = time.perf_counter() - start
    print(f"[floorplan-service] job {job_id} completed in {elapsed:.2f}s")
    return FloorplanJobCreated(jobId=job_id, status="done")


@app.get("/jobs/{job_id}")
async def get_floorplan_job(job_id: str) -> dict:
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/jobs/{job_id}/pointcloud")
async def get_job_pointcloud(
    job_id: str,
    source: str = Query(default="auto", pattern="^(auto|fused|sparse|plane)$"),
):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    pointcloud_path = _resolve_pointcloud_path(job, source=source)
    if not pointcloud_path:
        raise HTTPException(status_code=404, detail=f"No point cloud found for source='{source}'")
    return FileResponse(
        path=str(pointcloud_path),
        media_type="application/octet-stream",
        filename=pointcloud_path.name,
    )


@app.get("/jobs/{job_id}/viewer", response_class=HTMLResponse)
async def view_job_pointcloud(
    job_id: str,
    source: str = Query(default="auto", pattern="^(auto|fused|sparse|plane)$"),
):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    pointcloud_path = _resolve_pointcloud_path(job, source=source)
    if not pointcloud_path:
        raise HTTPException(status_code=404, detail=f"No point cloud found for source='{source}'")

    html = f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Point Cloud Viewer — {job_id}</title>
    <script type="importmap">
    {{
      "imports": {{
        "three": "https://unpkg.com/three@0.161.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.161.0/examples/jsm/"
      }}
    }}
    </script>
    <style>
      html, body {{ margin: 0; height: 100%; background: #111; color: #ddd; font-family: Arial, sans-serif; }}
      #info {{ position: fixed; top: 10px; left: 12px; z-index: 10; background: rgba(0,0,0,.55); padding: 8px 10px; border-radius: 6px; font-size: 12px; }}
      #panel {{ position: fixed; top: 10px; right: 12px; z-index: 10; background: rgba(0,0,0,.55); padding: 8px 10px; border-radius: 6px; font-size: 12px; }}
      #c {{ width: 100%; height: 100%; display: block; }}
    </style>
  </head>
  <body>
    <div id="info">Job: {job_id}<br/>Point cloud: {pointcloud_path.name}<br/>Source: {source}</div>
    <div id="panel">
      Source:
      <select id="src">
        <option value="auto">auto</option>
        <option value="fused">fused</option>
        <option value="sparse">sparse</option>
        <option value="plane">plane</option>
      </select>
    </div>
    <canvas id="c"></canvas>
    <script type="module">
      import * as THREE from 'three';
      import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
      import {{ PLYLoader }} from 'three/addons/loaders/PLYLoader.js';

      const info = document.getElementById('info');
      const srcSelect = document.getElementById('src');
      srcSelect.value = '{source}';
      srcSelect.addEventListener('change', () => {{
        const url = new URL(window.location.href);
        url.searchParams.set('source', srcSelect.value);
        window.location.href = url.toString();
      }});

      const canvas = document.getElementById('c');
      const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});
      renderer.setPixelRatio(window.devicePixelRatio || 1);
      renderer.setSize(window.innerWidth, window.innerHeight);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0f1116);

      const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.001, 1e9);
      camera.position.set(2, 2, 2);

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;

      scene.add(new THREE.AxesHelper(1.0));
      scene.add(new THREE.GridHelper(4, 20, 0x3a3a3a, 0x242424));
      scene.add(new THREE.HemisphereLight(0xffffff, 0x222233, 1.2));

      const loader = new PLYLoader();
      loader.load('/jobs/{job_id}/pointcloud?source={source}', (geometry) => {{
        // Recenter for stable camera framing
        geometry.computeBoundingBox();
        const bbox = geometry.boundingBox;
        if (bbox) {{
          const center = new THREE.Vector3();
          bbox.getCenter(center);
          geometry.translate(-center.x, -center.y, -center.z);
        }}

        geometry.computeBoundingSphere();
        const bs = geometry.boundingSphere;
        const radius = bs ? Math.max(bs.radius, 1e-3) : 1.0;

        // Force a fixed bright color because many PLY files have dark/invalid vertex colors.
        const pointSizePx = Math.max(3, Math.min(12, 320 / radius));
        const material = new THREE.PointsMaterial({{
          size: pointSizePx,
          sizeAttenuation: false,
          color: 0x00e5ff,
          vertexColors: false
        }});

        const points = new THREE.Points(geometry, material);
        scene.add(points);

        // Fit camera to data
        controls.target.set(0, 0, 0);
        const dist = radius * 2.6;
        camera.position.set(dist, dist, dist);
        camera.near = Math.max(0.001, radius / 1000);
        camera.far = Math.max(1000, radius * 1000);
        camera.updateProjectionMatrix();
        controls.update();

        const vertexCount = geometry.getAttribute('position')?.count || 0;
        info.innerHTML += `<br/>Points: ${{vertexCount}}<br/>Radius: ${{radius.toFixed(3)}}`;
      }}, undefined, (err) => {{
        info.innerHTML += '<br/>Erreur chargement PLY';
        console.error(err);
      }});

      function animate() {{
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
      }}
      animate();

      window.addEventListener('resize', () => {{
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
      }});
    </script>
  </body>
</html>"""
    return HTMLResponse(content=html)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=False)

