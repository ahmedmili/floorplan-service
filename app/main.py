import time
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from .models import FloorplanJobCreated, FloorplanJobRequest
from .pipeline import create_and_run_job, get_job, list_jobs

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


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    html = """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Floorplan Service Dashboard</title>
    <style>
      :root {
        color-scheme: dark;
      }
      body {
        margin: 0;
        font-family: Arial, sans-serif;
        background: #0f1116;
        color: #dde4f1;
      }
      .wrap {
        max-width: 980px;
        margin: 0 auto;
        padding: 24px;
      }
      h1 {
        margin: 0 0 8px 0;
      }
      .hint {
        margin: 0 0 18px 0;
        color: #9fb2cc;
      }
      .card {
        background: #171b22;
        border: 1px solid #2a3140;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 14px;
      }
      label {
        display: block;
        font-size: 13px;
        margin-bottom: 6px;
        color: #9fb2cc;
      }
      input, select, button {
        width: 100%;
        box-sizing: border-box;
        border: 1px solid #2d3950;
        background: #111723;
        color: #dde4f1;
        border-radius: 8px;
        padding: 9px 10px;
      }
      .row {
        display: grid;
        grid-template-columns: 1fr 140px 200px;
        gap: 10px;
      }
      .mt {
        margin-top: 10px;
      }
      button {
        cursor: pointer;
        background: #2f6feb;
        border-color: #2f6feb;
        font-weight: bold;
      }
      button:disabled {
        cursor: wait;
        opacity: 0.75;
      }
      .status {
        margin-top: 10px;
        min-height: 18px;
        font-size: 13px;
      }
      .jobs {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 12px;
      }
      .job {
        background: #121722;
        border: 1px solid #2a3140;
        border-radius: 10px;
        overflow: hidden;
      }
      .job .meta {
        padding: 10px;
        border-bottom: 1px solid #2a3140;
      }
      .job img {
        width: 100%;
        height: 180px;
        object-fit: contain;
        background: #0e1320;
        display: block;
      }
      .links {
        padding: 10px;
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
      }
      a {
        color: #6ea8fe;
        text-decoration: none;
      }
    </style>
  </head>
  <body>
    <div class="wrap">
      <h1>Floorplan Dashboard</h1>
      <p class="hint">Create jobs and preview outputs from your browser.</p>

      <div class="card">
        <form id="jobForm">
          <label for="videoUrl">Video path (local file path or URL)</label>
          <input id="videoUrl" name="videoUrl" placeholder="C:/Users/.../myhome.mp4" required />

          <div class="row mt">
            <div>
              <label for="fps">FPS (1-5)</label>
              <input id="fps" name="fps" type="number" min="1" max="5" value="3" required />
            </div>
            <div>
              <label for="estimateDimensions">Estimate dimensions</label>
              <select id="estimateDimensions" name="estimateDimensions">
                <option value="true" selected>true</option>
                <option value="false">false</option>
              </select>
            </div>
            <div style="display:flex;align-items:flex-end;">
              <button id="submitBtn" type="submit">Run Job</button>
            </div>
          </div>
        </form>
        <div id="status" class="status"></div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <strong>Recent Jobs</strong>
          <button id="refreshBtn" style="width:auto;padding:7px 12px;">Refresh</button>
        </div>
        <div id="jobs" class="jobs"></div>
      </div>
    </div>

    <script>
      const jobForm = document.getElementById('jobForm');
      const submitBtn = document.getElementById('submitBtn');
      const refreshBtn = document.getElementById('refreshBtn');
      const statusEl = document.getElementById('status');
      const jobsEl = document.getElementById('jobs');

      function setStatus(message, isError = false) {
        statusEl.textContent = message || '';
        statusEl.style.color = isError ? '#ff8a8a' : '#8ddeaa';
      }

      function esc(value) {
        return String(value || '')
          .replaceAll('&', '&amp;')
          .replaceAll('<', '&lt;')
          .replaceAll('>', '&gt;')
          .replaceAll('"', '&quot;')
          .replaceAll("'", '&#39;');
      }

      function jobCard(job) {
        const id = esc(job.jobId);
        const fps = esc(job.fps);
        const status = esc(job.status);
        return `
          <div class="job">
            <div class="meta">
              <div><strong>${id}</strong></div>
              <div>Status: ${status} - FPS: ${fps}</div>
            </div>
            <img src="/jobs/${id}/preview" alt="preview ${id}" loading="lazy" />
            <div class="links">
              <a href="/jobs/${id}" target="_blank">job json</a>
              <a href="/jobs/${id}/viewer" target="_blank">3D viewer</a>
              <a href="/jobs/${id}/preview" target="_blank">png</a>
            </div>
          </div>
        `;
      }

      async function loadJobs() {
        try {
          const res = await fetch('/jobs?limit=30');
          if (!res.ok) throw new Error('Unable to fetch jobs');
          const jobs = await res.json();
          jobsEl.innerHTML = jobs.length
            ? jobs.map(jobCard).join('')
            : '<div>No jobs found yet.</div>';
        } catch (err) {
          jobsEl.innerHTML = `<div style="color:#ff8a8a;">${esc(err.message)}</div>`;
        }
      }

      jobForm.addEventListener('submit', async (event) => {
        event.preventDefault();
        setStatus('Running job... this can take a while.');
        submitBtn.disabled = true;
        try {
          const payload = {
            videoUrl: document.getElementById('videoUrl').value.trim(),
            fps: Number(document.getElementById('fps').value || 3),
            estimateDimensions: document.getElementById('estimateDimensions').value === 'true'
          };
          const res = await fetch('/jobs/floorplan', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          });
          if (!res.ok) {
            let message = 'Job creation failed';
            try {
              const body = await res.json();
              message = body.detail || message;
            } catch {}
            throw new Error(message);
          }
          const created = await res.json();
          setStatus(`Job ${created.jobId} completed.`);
          await loadJobs();
        } catch (err) {
          setStatus(err.message || 'Unexpected error', true);
        } finally {
          submitBtn.disabled = false;
        }
      });

      refreshBtn.addEventListener('click', loadJobs);
      loadJobs();
    </script>
  </body>
</html>"""
    return HTMLResponse(content=html)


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


@app.get("/jobs")
async def get_floorplan_jobs(limit: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    return list_jobs(limit=limit)


@app.get("/jobs/{job_id}/preview")
async def get_job_preview(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    png_path = Path(((job.get("result") or {}).get("plan_png") or ""))
    if not png_path.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path=str(png_path), media_type="image/png", filename=png_path.name)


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

