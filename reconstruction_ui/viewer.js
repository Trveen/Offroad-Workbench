import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const byId = (id) => document.getElementById(id);
const stage = byId("viewports");
const params = new URLSearchParams(location.search);
const projectId = params.get("project");
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const modes = ["base", "refined", "compare"];
const format = new Intl.NumberFormat("zh-CN");
const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 1000);
const target = new THREE.Vector3();
const worldUp = new THREE.Vector3(0, -1, 0);
const keys = new Set();
let project, panes = {}, mode, controls, trajectory = [], samples = [], bounds;
let initialCamera = false, frameRequest, previousTime = 0, frames = 0, fpsTime = 0;
let currentSwitch = 0, shuttingDown = false;

function notify(message, error = false) {
  const status = byId("viewer-state");
  status.replaceChildren(document.createElement("i"), document.createTextNode(" " + message));
  status.firstChild.className = "indicator";
  status.classList.toggle("ready", !error && message.includes("就绪"));
  byId("viewer-error").hidden = !error;
  byId("viewer-error").textContent = error ? message : "";
}

function assetUrl(path) {
  return "/api/projects/" + encodeURIComponent(projectId) + "/asset/" + path.split("/").map(encodeURIComponent).join("/");
}

function activePanes() {
  return mode === "compare" ? [panes.base, panes.refined] : [panes[mode]].filter(Boolean);
}

function vec(row) {
  return new THREE.Vector3(row[0], row[1], row[2]);
}

function basis(row) {
  const r = row.world_to_camera;
  return {right: vec(r[0]).normalize(), up: vec(r[1]).negate().normalize(), forward: vec(r[2]).normalize()};
}

function quantile(values, fraction) {
  if (!values.length) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * fraction)];
}

function sampleGeometry(mesh) {
  const points = [];
  const count = Math.max(mesh.numSplats || 0, mesh.splats?.getNumSplats() || 0);
  const stride = Math.max(1, Math.ceil(count / 4500));
  mesh.forEachSplat((index, center, _scales, _quaternion, opacity) => {
    if (index % stride === 0 && opacity > 0.005 && [center.x, center.y, center.z].every(Number.isFinite)) {
      points.push(center.clone());
    }
  });
  if (points.length < 5) {
    const box = mesh.getBoundingBox();
    if (!box.isEmpty()) points.push(box.min.clone(), box.max.clone(), box.getCenter(new THREE.Vector3()));
  }
  const center = new THREE.Vector3(...["x", "y", "z"].map((key) => quantile(points.map(point => point[key]), 0.5)));
  const radius = Math.max(0.001, quantile(points.map(point => point.distanceTo(center)), 0.9));
  return {points, center, radius};
}

function projectionSetup(radius) {
  camera.near = Math.max(0.001, radius * 0.0001);
  camera.far = Math.max(100, radius * 150);
  camera.updateProjectionMatrix();
}

function resetControls(up, lookAt) {
  controls?.dispose();
  camera.up.copy(up).normalize();
  target.copy(lookAt);
  controls = new OrbitControls(camera, stage);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.rotateSpeed = 0.75;
  controls.zoomSpeed = 0.9;
  controls.panSpeed = 0.8;
  controls.minDistance = 0.001;
  controls.maxDistance = Math.max(100, (bounds?.radius || 1) * 150);
  controls.addEventListener("start", () => { byId("camera-select").value = ""; });
  controls.update();
}

function selectCamera(index) {
  const row = trajectory[index];
  if (!row) return false;
  const {right, up, forward} = basis(row);
  camera.position.copy(vec(row.center));
  // COLMAP/OpenCV looks along +Z with image Y down; Three.js camera looks along -Z with Y up.
  const rotation = new THREE.Matrix4().makeBasis(right, up, forward.clone().negate());
  camera.quaternion.setFromRotationMatrix(rotation);
  const height = project.image_sizes?.render?.[1] || project.metrics?.image_size?.[1];
  const fy = row.intrinsics?.[1]?.[1];
  camera.fov = height > 0 && fy > 0 ? 2 * Math.atan(height / (2 * fy)) * 180 / Math.PI : 55;
  const forwardDepth = samples.map(point => point.clone().sub(camera.position)).filter(delta => {
    const z = delta.dot(forward);
    return z > 0.01 && Math.abs(delta.dot(up)) < z * 0.9 && Math.abs(delta.dot(right)) < z * 1.4;
  }).map(delta => delta.dot(forward));
  const distance = Math.max(0.05, quantile(forwardDepth, 0.35) || (bounds?.radius || 1));
  resetControls(up, camera.position.clone().addScaledVector(forward, distance));
  projectionSetup(bounds?.radius || distance);
  byId("camera-select").value = String(index);
  return true;
}

function focusModel() {
  if (!bounds) return;
  const direction = camera.position.clone().sub(controls?.target || bounds.center);
  if (direction.lengthSq() < 1e-8) direction.set(1, 0.5, 1);
  camera.fov = 55;
  camera.position.copy(bounds.center).addScaledVector(direction.normalize(), bounds.radius * 2.6);
  resetControls(controls ? camera.up.clone() : worldUp, bounds.center);
  projectionSetup(bounds.radius);
  byId("camera-select").value = "";
}

function resetView() {
  const training = trajectory.map((row, index) => ({row, index})).filter(item => item.row.split === "train");
  if (training.length && selectCamera(training[Math.floor(training.length / 2)].index)) return;
  if (trajectory.length && selectCamera(Math.floor(trajectory.length / 2))) return;
  focusModel();
}

function lineSegments(segments) {
  const positions = [], colors = [];
  for (const {a, b, color} of segments) {
    positions.push(...a.toArray(), ...b.toArray());
    colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({vertexColors: true, depthTest: false}));
}

function cameraOverlay(radius) {
  const group = new THREE.Group();
  const trainColor = new THREE.Color("#8fe2c4");
  const heldColor = new THREE.Color("#ffca8a");
  const points = trajectory.map(row => vec(row.center));
  const spacing = quantile(points.slice(1).map((point, index) => point.distanceTo(points[index])).filter(x => x > 0.0001), 0.5);
  const scale = Math.max(0.001, Math.min(radius * 0.1, Math.max(spacing * 0.35, radius * 0.012)));
  const segments = [];
  for (let i = 1; i < points.length; i++) segments.push({a: points[i - 1], b: points[i], color: trainColor});
  for (let i = 0; i < trajectory.length; i++) {
    const row = trajectory[i], center = points[i];
    const {right, up, forward} = basis(row);
    const depth = center.clone().addScaledVector(forward, scale);
    const corners = [
      depth.clone().addScaledVector(right, scale * 0.5).addScaledVector(up, scale * 0.33),
      depth.clone().addScaledVector(right, -scale * 0.5).addScaledVector(up, scale * 0.33),
      depth.clone().addScaledVector(right, -scale * 0.5).addScaledVector(up, -scale * 0.33),
      depth.clone().addScaledVector(right, scale * 0.5).addScaledVector(up, -scale * 0.33)
    ];
    const color = row.split === "holdout" ? heldColor : trainColor;
    for (let corner = 0; corner < corners.length; corner++) {
      segments.push({a: center, b: corners[corner], color});
      segments.push({a: corners[corner], b: corners[(corner + 1) % 4], color});
    }
  }
  const lines = lineSegments(segments);
  lines.renderOrder = 1000;
  group.add(lines);
  return group;
}

function disposeOverlay(object) {
  object?.traverse(child => {
    child.geometry?.dispose();
    child.material?.dispose();
  });
}

class ModelPane {
  constructor(name, path, score) {
    this.name = name;
    this.path = path;
    this.score = score;
    this.element = byId(name + "-pane");
    this.host = byId(name + "-canvas");
    this.loading = byId(name + "-loading");
    this.info = byId(name + "-info");
    this.ready = false;
  }

  setStatus(text, failed = false) {
    this.loading.hidden = false;
    this.loading.classList.toggle("failed", failed);
    this.loading.lastElementChild.textContent = text;
  }

  async load() {
    if (this.ready) return;
    if (!this.promise) {
      this.promise = this.initialize().catch(error => {
        this.dispose();
        this.promise = null;
        this.setStatus("模型加载失败：" + error.message, true);
        throw error;
      });
    }
    return this.promise;
  }

  async initialize() {
    this.setStatus("正在读取模型…");
    this.renderer = new THREE.WebGLRenderer({antialias: false, powerPreference: "high-performance"});
    this.renderer.setClearColor(backgroundColor());
    this.disposing = false;
    this.renderer.domElement.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      if (this.disposing || shuttingDown) return;
      this.ready = false;
      this.setStatus("WebGL 渲染上下文已丢失，请刷新查看器。", true);
      notify("GPU 渲染上下文已丢失", true);
    });
    this.host.replaceChildren(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.spark = new SparkRenderer({renderer: this.renderer});
    this.scene.add(this.spark);
    this.mesh = new SplatMesh({
      url: assetUrl(this.path), lod: false,
      onProgress: event => {
        if (event.lengthComputable && event.total) this.setStatus("正在读取模型 " + Math.round(event.loaded / event.total * 100) + "%");
      }
    });
    this.mesh.maxSh = 3;
    this.scene.add(this.mesh);
    await this.mesh.initialized;
    if (shuttingDown) return;
    this.geometry = sampleGeometry(this.mesh);
    this.count = this.mesh.numSplats || this.mesh.splats?.getNumSplats() || 0;
    if (!this.count) throw new Error("文件中没有可渲染的高斯");
    this.info.textContent = format.format(this.count) + " 个高斯" +
      (Number.isFinite(this.score) ? " · PSNR " + this.score.toFixed(2) + " dB" : "");
    this.overlay = cameraOverlay(this.geometry.radius);
    this.overlay.visible = byId("trajectory-toggle").checked;
    this.axes = new THREE.AxesHelper(Math.max(0.1, this.geometry.radius * 0.2));
    this.axes.visible = byId("axes-toggle").checked;
    this.scene.add(this.overlay, this.axes);
    this.viewCamera = camera.clone();
    this.ready = true;
    this.loading.hidden = true;
    this.resize();
  }

  resize() {
    if (!this.renderer || this.element.hidden) return;
    const width = this.host.clientWidth, height = this.host.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(2, Number(byId("quality-select").value) * Math.min(devicePixelRatio || 1, 1.5));
    if (this.width === width && this.height === height && this.ratio === ratio) return;
    this.width = width; this.height = height; this.ratio = ratio;
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
  }

  render() {
    if (!this.ready || this.element.hidden || !this.width || !this.height) return;
    this.viewCamera.copy(camera);
    this.viewCamera.aspect = this.width / this.height;
    // Keep the original horizontal view visible when the compare panes are narrower.
    const sourceSize = project.image_sizes?.render || project.metrics?.image_size;
    const referenceAspect = sourceSize ? sourceSize[0] / sourceSize[1] : 1.6;
    const factor = Math.max(1, referenceAspect / this.viewCamera.aspect);
    this.viewCamera.fov = Math.min(105, 2 * Math.atan(Math.tan(camera.fov * Math.PI / 360) * factor) * 180 / Math.PI);
    this.viewCamera.updateProjectionMatrix();
    this.renderer.render(this.scene, this.viewCamera);
  }

  dispose() {
    this.disposing = true;
    this.ready = false;
    disposeOverlay(this.overlay);
    disposeOverlay(this.axes);
    this.mesh?.dispose();
    this.spark?.dispose();
    this.renderer?.dispose();
    this.renderer?.forceContextLoss();
    this.host.replaceChildren();
    this.renderer = this.spark = this.mesh = undefined;
    this.width = this.height = undefined;
  }
}

function backgroundColor() {
  return {black: "#000000", gray: "#30383a", white: "#ffffff"}[byId("background-select").value] || "#000000";
}

function updateModelDetails() {
  const details = byId("model-details");
  const items = [];
  const active = activePanes().filter(pane => pane.ready);
  if (active.length) {
    for (const pane of active) items.push([pane.name === "base" ? "原始高斯" : "优化后高斯", format.format(pane.count)]);
    if (active.length === 2 && Number.isFinite(panes.base.score) && Number.isFinite(panes.refined.score)) {
      items.push(["原始 PSNR", panes.base.score.toFixed(2) + " dB"], ["优化后 PSNR", panes.refined.score.toFixed(2) + " dB"]);
    } else if (Number.isFinite(active[0].score)) {
      items.push(["PSNR", active[0].score.toFixed(2) + " dB"]);
    }
    const size = project.image_sizes?.render || project.metrics?.image_size;
    if (size) items.push(["训练分辨率", size.join(" × ")]);
  }
  items.push(["渲染格式", "3DGS PLY"], ["球谐颜色", "最高 SH3"]);
  details.replaceChildren(...items.flatMap(([title, value]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = title; dd.textContent = value;
    return [dt, dd];
  }));
}

async function setMode(next) {
  if (!modes.includes(next) || (next !== "base" && !panes.refined)) next = "base";
  const switchId = ++currentSwitch;
  mode = next;
  panes.base.element.hidden = next === "refined";
  byId("refined-pane").hidden = next === "base";
  stage.classList.toggle("compare", next === "compare");
  modeButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
  notify("正在加载模型");
  byId("screenshot").disabled = true;
  try {
    const active = activePanes();
    await Promise.all(active.map(pane => pane.load()));
    if (switchId !== currentSwitch || shuttingDown) return;
    if (!initialCamera) {
      const geometry = active[0].geometry;
      bounds = {radius: geometry.radius, center: geometry.center};
      samples = geometry.points;
      initialCamera = true;
      resetView();
      byId("camera-select").disabled = !trajectory.length;
      byId("reset-view").disabled = false;
      byId("fit-view").disabled = false;
    }
    active.forEach(pane => pane.resize());
    updateModelDetails();
    byId("screenshot").disabled = false;
    notify("模型就绪");
  } catch (error) {
    if (switchId === currentSwitch) notify("查看器加载失败：" + error.message, true);
  }
}

function moveCamera(delta) {
  if (!controls || !keys.size) return;
  const forward = camera.getWorldDirection(new THREE.Vector3());
  const up = camera.up.clone().normalize();
  const right = new THREE.Vector3().crossVectors(forward, up).normalize();
  const offset = new THREE.Vector3();
  if (keys.has("w")) offset.add(forward);
  if (keys.has("s")) offset.sub(forward);
  if (keys.has("d")) offset.add(right);
  if (keys.has("a")) offset.sub(right);
  if (keys.has("e")) offset.add(up);
  if (keys.has("q")) offset.sub(up);
  if (offset.lengthSq()) {
    const distance = Math.max(0.01, camera.position.distanceTo(controls.target));
    offset.normalize().multiplyScalar(delta * distance * (keys.has("shift") ? 1.8 : 0.65));
    camera.position.add(offset);
    controls.target.add(offset);
    byId("camera-select").value = "";
  }
}

function animate(time) {
  const delta = previousTime ? Math.min(0.1, (time - previousTime) / 1000) : 0;
  previousTime = time;
  moveCamera(delta);
  controls?.update();
  for (const pane of activePanes()) pane.render();
  if (!fpsTime) fpsTime = time;
  frames++;
  if (time - fpsTime >= 1000) {
    const loaded = activePanes().some(pane => pane.ready);
    byId("frame-info").textContent = loaded ? (frames * 1000 / (time - fpsTime)).toFixed(0) + " FPS" : "— FPS";
    fpsTime = time;
    frames = 0;
  }
  if (!shuttingDown) frameRequest = requestAnimationFrame(animate);
}

function saveScreenshot() {
  const views = activePanes();
  if (!views.length || views.some(pane => !pane.ready)) return;
  const sizes = views.map(pane => pane.renderer.domElement);
  const caption = views.length > 1 ? 32 : 0;
  const canvas = document.createElement("canvas");
  canvas.width = sizes.reduce((sum, pane) => sum + pane.width, 0);
  canvas.height = Math.max(...sizes.map(pane => pane.height)) + caption;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#101416"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  let x = 0;
  views.forEach((pane, index) => {
    pane.render();
    const source = sizes[index];
    ctx.drawImage(source, x, caption);
    if (caption) {
      ctx.font = "bold 17px sans-serif"; ctx.fillStyle = "#e6f4ee";
      ctx.fillText(pane.name === "base" ? "原始 3DGS 模型" : "Difix3D 优化后模型", x + 12, 23);
    }
    x += source.width;
  });
  canvas.toBlob(blob => {
    if (!blob) { notify("截图生成失败，请重试。", true); return; }
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "offroad-viewer-" + projectId + "-" + mode + ".png";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }, "image/png");
}

function attachControls() {
  modeButtons.forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));
  stage.addEventListener("pointerdown", () => stage.focus({preventScroll: true}));
  byId("camera-select").addEventListener("change", event => {
    if (event.target.value !== "") selectCamera(Number(event.target.value));
  });
  byId("reset-view").addEventListener("click", resetView);
  byId("fit-view").addEventListener("click", focusModel);
  byId("trajectory-toggle").addEventListener("change", event => {
    for (const pane of Object.values(panes)) if (pane.overlay) pane.overlay.visible = event.target.checked;
  });
  byId("axes-toggle").addEventListener("change", event => {
    for (const pane of Object.values(panes)) if (pane.axes) pane.axes.visible = event.target.checked;
  });
  byId("background-select").addEventListener("change", () => {
    for (const pane of Object.values(panes)) pane.renderer?.setClearColor(backgroundColor());
  });
  const resize = () => Object.values(panes).forEach(pane => pane.resize());
  byId("quality-select").addEventListener("change", resize);
  new ResizeObserver(resize).observe(stage);
  window.addEventListener("keydown", event => {
    const key = event.key.toLowerCase();
    if (event.target.tagName === "INPUT" || event.target.tagName === "SELECT" || !["w", "a", "s", "d", "q", "e", "shift"].includes(key)) return;
    keys.add(key); event.preventDefault();
  });
  window.addEventListener("keyup", event => keys.delete(event.key.toLowerCase()));
  window.addEventListener("blur", () => keys.clear());
  byId("screenshot").addEventListener("click", saveScreenshot);
  byId("fullscreen").addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen();
      else notify("当前窗口不支持网页全屏，请使用桌面窗口最大化。", true);
    } catch (error) { notify("无法切换全屏：" + error.message, true); }
  });
  document.addEventListener("fullscreenchange", () => {
    byId("fullscreen").textContent = document.fullscreenElement ? "退出全屏" : "全屏";
    resize();
  });
  window.addEventListener("pageshow", event => { if (event.persisted) location.reload(); });
  window.addEventListener("pagehide", () => {
    shuttingDown = true;
    cancelAnimationFrame(frameRequest);
    controls?.dispose();
    for (const pane of Object.values(panes)) pane.dispose();
  });
}

async function initialize() {
  if (!projectId || !/^[a-zA-Z0-9-]+$/.test(projectId)) throw new Error("缺少有效的重建任务编号");
  byId("back-link").href = "/?project=" + encodeURIComponent(projectId);
  const response = await fetch("/api/projects/" + encodeURIComponent(projectId));
  if (!response.ok) throw new Error("无法读取该重建任务");
  project = await response.json();
  byId("viewer-title").textContent = project.title;
  if (!project.model) throw new Error("该任务尚未生成可查看的高斯模型");

  trajectory = (project.trajectory || []).filter(row => row.center?.length === 3 &&
    row.world_to_camera?.length === 3 && row.world_to_camera.every(line => line?.length === 4));
  const cameraSelect = byId("camera-select");
  trajectory.forEach((row, index) => {
    cameraSelect.append(new Option((index + 1) + " · " + (row.split === "holdout" ? "留出" : "训练") + " · " + row.image, String(index)));
  });
  const trainCount = trajectory.filter(row => row.split === "train").length;
  byId("trajectory-info").textContent = trajectory.length ? trainCount + " 个训练机位 · " + (trajectory.length - trainCount) + " 个留出机位" : "没有完整的相机位姿";
  byId("trajectory-toggle").disabled = !trajectory.length;
  const scale = project.pipeline?.preprocessing || project.algorithms?.preprocessing;
  byId("coordinate-info").textContent = (scale ? scale.toUpperCase() + " · " : "") + "相对场景坐标";
  panes.base = new ModelPane("base", project.model, project.metrics?.holdout_mean_psnr_db);
  const refinement = project.refinement;
  if (refinement?.output && refinement.report?.model) {
    panes.refined = new ModelPane("refined", refinement.output + "/" + refinement.report.model, refinement.report.mean_psnr_db);
  }
  modeButtons.forEach(button => button.disabled = button.dataset.mode !== "base" && !panes.refined);
  attachControls();
  frameRequest = requestAnimationFrame(animate);
  await setMode(params.get("mode") || "base");
}

initialize().catch(error => {
  notify(error.message, true);
  const loading = byId("base-loading");
  loading.classList.add("failed"); loading.lastElementChild.textContent = error.message;
});
