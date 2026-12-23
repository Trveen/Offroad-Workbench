"use strict";

const byId = (id) => document.getElementById(id);
let token = document.querySelector('meta[name="console-token"]').content;
const states = {
  complete: "已完成", running: "运行中", stopping: "正在停止", failed: "失败",
  cancelled: "已取消", interrupted: "已中断",
};
const modes = {
  acceptance: "历史验收", bag: "ROS 2 录包", images: "图像序列", video: "视频文件", record: "相机录制",
};
const stages = [
  ["source", "输入与回放"], ["prepare", "图像预处理"], ["vggt", "几何初始化"], ["heatmaps", "SDS-GS 热力图"],
  ["train", "高斯训练"], ["render", "训练视角渲染"], ["evaluate", "留出视角评测"],
  ["difix", "Difix 修复"], ["difix3d", "Difix 三维优化"],
];
const repairLabels = { full: "整帧", selected: "选区" };
let algorithmCatalog;
const algorithmNames = {
  vggt: "VGGT", colmap: "COLMAP", fastgs: "FastGS", "3dgs": "3DGS", "sds-gs": "FastGS + SDS-GS",
  none: "不修复", full: "Difix 整帧", selected: "Difix 选区", both: "Difix 整帧 + 选区", difix3d: "Difix3D"
};
function algorithmsFor(data) {
  return {preprocessing: "vggt", reconstruction: "fastgs", repair: data.difix || "none",
    ...data.pipeline, ...data.algorithms};
}
function geometryName(data) { return algorithmNames[algorithmsFor(data).preprocessing] || "几何"; }
function reconstructionName(data) { return algorithmNames[algorithmsFor(data).reconstruction] || "重建"; }

const integer = new Intl.NumberFormat("zh-CN");
const svgNS = "http://www.w3.org/2000/svg";
const dialog = byId("job-dialog");
const form = byId("job-form");
let selected = "";
let initialProject = new URLSearchParams(location.search).get("project");
let project = null;
let active = "";
let selectionVersion = 0;
let logStage = "";
let frameIndex = 0;
let renderedList = "";
let readyFrames = "";
let logVersion = 0;
let showArchived = false;
let canArchive = false;
let comparisonVariant = "base";
let liveIndex = 0;
let followLive = true;
let livePlayback;
let liveInputChoice = "";
let liveInputKey = "";
let liveProject = "";
let liveWasRunning = false;

function element(tag, value, style) {
  const item = document.createElement(tag);
  if (value !== undefined) item.textContent = value;
  if (style) item.className = style;
  return item;
}

function asset(id, key) {
  return "/api/projects/" + encodeURIComponent(id) + "/asset/" + key;
}

async function request(path, data) {
  const post = data !== undefined;
  const send = () => fetch(path, post ? {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Console-Token": token },
    body: JSON.stringify(data),
  } : {});
  const read = (response) => response.headers.get("Content-Type")?.startsWith("application/json") ? response.json() : {};
  let response = await send();
  let json = await read(response);
  if (post && response.status === 403 && json.code === "console_session_expired") {
    token = (await request("/api/console-session")).token;
    response = await send();
    json = await read(response);
  }
  if (!response.ok) throw new Error(json.error || `请求失败（HTTP ${response.status}）`);
  return json;
}

function connection(ok) {
  const label = byId("connection");
  label.classList.toggle("offline", !ok);
  label.replaceChildren(element("i", undefined, "indicator"), document.createTextNode(ok ? " 服务已连接" : " 服务连接中断"));
}

function renderList(projects) {
  const fingerprint = JSON.stringify([selected, projects.map((item) => [item.id, item.state, item.title])]);
  if (fingerprint === renderedList) return;
  renderedList = fingerprint;
  byId("project-count").textContent = projects.length;
  byId("project-list").replaceChildren(...projects.map((item) => {
    const button = element("button", undefined, "project-link");
    button.type = "button";
    if (item.id === selected) button.setAttribute("aria-current", "true");
    let thumb = element("span", item.mode === "record" ? "◉" : "◇", "project-placeholder");
    if (item.mode === "acceptance") {
      thumb = element("img");
      thumb.src = asset(item.id, "holdout/gt/frame_000004.png");
      thumb.alt = "";
    }
    const content = element("span", undefined, "project-text");
    const time = item.created.slice(11, 19);
    const type = item.source_only && ["bag", "video"].includes(item.mode) ? "仅导出" : modes[item.mode];
    const description = [time, type, states[item.state]].filter(Boolean).join(" · ");
    content.append(element("strong", item.title), element("small", description));
    button.title = `${item.title} · ${item.created.slice(0, 10)} · ${description}`;
    button.append(thumb, content);
    button.addEventListener("click", () => selectProject(item.id));
    return button;
  }));
}

function updateState(data) {
  byId("project-title").textContent = data.title;
  const chosen = algorithmsFor(data);
  byId("project-source").textContent = data.source_only ? modes[data.mode]
    : [modes[data.mode], geometryName(data), reconstructionName(data), algorithmNames[chosen.repair]].filter(Boolean).join(" · ");
  byId("task-date").textContent = data.created.slice(0, 19).replace("T", " ");
  const badge = byId("project-state");
  badge.textContent = states[data.state];
  badge.dataset.state = data.state;
  const stop = byId("stop-job");
  stop.hidden = active !== data.id;
  stop.textContent = data.mode === "record" ? "结束并保存录制" : "停止任务";
  const archive = byId("archive-record");
  archive.hidden = !canArchive || active === data.id;
  archive.textContent = showArchived ? "恢复记录" : "移出列表";
  const error = byId("job-error");
  error.hidden = !(data.error || data.warning);
  error.textContent = data.error || data.warning || "";
}

function describeSize(size) {
  return size.join(" × ");
}

function updateImageSize(data) {
  const size = data.image_sizes?.render || data.metrics.image_size;
  const workspace = byId("record-workspace");
  const compare = byId("compare-view");
  if (size) {
    const [width, height] = size;
    workspace.style.setProperty("--image-aspect", `${width} / ${height}`);
    if (width < height) compare.style.setProperty("--preview-max-width", Math.round(680 * width / height) + "px");
    else compare.style.removeProperty("--preview-max-width");
  } else {
    workspace.style.removeProperty("--image-aspect");
    compare.style.removeProperty("--preview-max-width");
  }
  byId("compare-hint").textContent = size ? `评测图尺寸 ${describeSize(size)} · 拖动分隔线切换视图` : "拖动分隔线切换视图";
}

function updatePipeline(data) {
  const list = byId("steps");
  const sourceName = { record: "录制图像与标定", bag: "ROS 2 回放与抽帧", images: "读取图像与时间戳", video: "视频抽帧" }[data.mode];
  const counts = data.metrics.training_frames + data.metrics.heldout_frames;
  const chosen = algorithmsFor(data);
  const hasDifix = ["full", "selected", "both"].includes(chosen.repair) || Boolean(data.repair?.mode);
  const difix = data.repair || {};
  const refine = data.refinement || {};
  const visibleStages = stages.filter(([key]) =>
    (key !== "heatmaps" || chosen.reconstruction === "sds-gs") &&
    (key !== "difix" || hasDifix) && (key !== "difix3d" || chosen.repair === "difix3d" || Boolean(refine.run)));
  const current = visibleStages.findIndex(([key]) => key === data.stage);
  list.style.setProperty("--stage-columns", visibleStages.length);
  const progress = data.iteration.length === 2 && data.iteration[1] ? Math.floor(data.iteration[0] * 100 / data.iteration[1]) : null;
  const frameInfo = counts ? `${counts} 帧 · ${data.metrics.training_frames} 帧训练 / ${data.metrics.heldout_frames} 帧留出`
    : data.recording ? `${data.recording.images} 张图像 · ${data.recording.camera_info} 条 CameraInfo`
      : data.source.selected_images ? `已选 ${data.source.selected_images} 帧`
        : data.live?.input_count ? `${data.live.input_count} 帧训练图像` : data.source_only ? "仅处理输入" : "";
  const sizes = data.image_sizes || {};
  const resolutions = sizes.source && sizes.vggt && sizes.render
    ? [`输入 ${describeSize(sizes.source)}`, `${geometryName(data)} ${describeSize(sizes.vggt)}`, `重建 ${describeSize(sizes.render)}`]
    : [];
  const initialization = data.pipeline?.initialization;
  const registered = initialization && chosen.preprocessing === "colmap"
    ? "COLMAP " + initialization.registered + "/" + initialization.input_views + (initialization.profile === "guided" ? " · 稳健重试通过" : "")
    : "";
  byId("pipeline-info").textContent = [frameInfo, ...resolutions, registered].filter(Boolean).join(" · ");
  list.replaceChildren(...visibleStages.map(([key, label], index) => {
    const entry = element("li", undefined, "step");
    let detail = "等待";
    let mark = String(index + 1);
    if ((data.source_only && index > 0)) {
      detail = "未启用";
    } else if ((key === "difix" && ["failed", "cancelled", "interrupted"].includes(difix.state))
        || (key === "difix3d" && ["failed", "cancelled", "interrupted"].includes(refine.state))) {
      entry.classList.add("failed");
      detail = states[key === "difix" ? difix.state : refine.state];
      mark = "!";
    } else if (data.state === "complete" || index < current) {
      entry.classList.add("done");
      detail = data.timings[key] === undefined ? "完成" : data.timings[key].toFixed(1) + " 秒";
      mark = "✓";
    } else if (index === current && data.state === "running") {
      entry.classList.add("running");
      if (key === "train" && progress !== null) detail = `${progress}% · ${data.iteration[0]}/${data.iteration[1]}`;
      else if (key === "difix" && difix.progress?.total) detail = `${difix.progress.done}/${difix.progress.total} 帧`;
      else if (key === "difix3d" && refine.progress?.total) detail = `${refine.progress.done}/${refine.progress.total}`;
      else detail = "进行中";
      mark = "●";
    } else if (index === current) {
      entry.classList.add("failed");
      detail = states[data.state];
      mark = "!";
    }
    const button = element("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String((logStage || defaultLog(data)) === key));
    button.append(element("span", mark, "step-mark"));
    const text = element("span");
    const stageLabel = key === "source" && sourceName ? sourceName :
      key === "vggt" ? geometryName(data) + " 初始化" :
      key === "train" ? reconstructionName(data) + " 训练" : label;
    text.append(element("strong", stageLabel), element("small", detail));
    button.append(text);
    button.addEventListener("click", () => {
      logStage = key;
      list.querySelectorAll('button[aria-pressed="true"]').forEach((item) => item.setAttribute("aria-pressed", "false"));
      button.setAttribute("aria-pressed", "true");
      updateLog(data);
    });
    entry.append(button);
    return entry;
  }));
}

function updateStats(data) {
  const metrics = data.metrics;
  const cells = [
    [data.timings.total === undefined && data.gpu_stats?.state === "running" ? "重建已用时" : "重建总耗时",
      (data.timings.total ?? data.gpu_stats?.elapsed_seconds)?.toFixed(2), "秒"],
    [reconstructionName(data) + " 训练", data.timings.train?.toFixed(2), "秒"],
    ["留出帧平均 PSNR", metrics.holdout_mean_psnr_db?.toFixed(2), "dB"],
    ["最终高斯数量", metrics.final_gaussians?.toLocaleString("zh-CN"), "个"],
  ];
  const gpu = data.gpu_stats;
  if (gpu?.samples) {
    cells.push(
      ["显存采样峰值（整卡）", (gpu.peak_mib / 1024).toFixed(2), "GiB"],
      [gpu.state === "running" ? "当前显存（整卡）" : "任务前显存（整卡）",
        ((gpu.state === "running" ? gpu.used_mib : gpu.baseline_mib) / 1024).toFixed(2), "GiB"]
    );
  }
  byId("stats").classList.toggle("with-gpu", !!gpu?.samples);
  byId("stats").hidden = data.source_only;
  byId("stats").replaceChildren(...cells.map(([label, value, unit], i) => {
    const stat = element("div", undefined, "panel stat");
    const detail = element("div");
    detail.append(element("strong", value ?? "—", i === 2 ? "accent" : ""));
    if (value !== undefined) detail.append(element("span", unit));
    stat.append(element("small", label), detail);
    return stat;
  }));
}

function showFrame(data, index) {
  const frames = data.metrics.holdout || [];
  if (!frames[index]) return;
  const frame = frames[index];
  frameIndex = index;
  const refined = comparisonVariant === "refined";
  const fixed = refined ? data.refinement?.report?.frames?.find((row) => row.image === frame.image)
    : data.repair?.modes?.[comparisonVariant]?.frames[index];
  const repaired = Boolean(fixed && fixed.image === frame.image);
  const variantPath = refined ? data.refinement.output + "/renders/" : "difix/" + comparisonVariant + "/";
  byId("reference-photo").src = asset(data.id, (repaired ? "holdout/renders/" : "holdout/gt/") + frame.image);
  byId("render-photo").src = asset(data.id, (repaired ? variantPath : "holdout/renders/") + frame.image);
  byId("compare-left-label").textContent = repaired ? reconstructionName(data) + " 渲染" : "评测参考图";
  byId("compare-right-label").textContent = repaired ? (refined ? "三维优化后" : "Difix " + repairLabels[comparisonVariant]) : reconstructionName(data) + " 渲染";
  byId("reference-photo").alt = byId("compare-left-label").textContent;
  byId("render-photo").alt = byId("compare-right-label").textContent;
  const score = byId("frame-score");
  score.textContent = repaired ? `${frame.psnr_db.toFixed(2)} → ${fixed.psnr_db.toFixed(2)} dB` : frame.psnr_db.toFixed(2) + " dB";
  byId("frame-list").querySelectorAll("button").forEach((button, order) => {
    button.setAttribute("aria-pressed", String(index === order));
  });
}

function updateComparison(data) {
  const frames = data.metrics.holdout || [];
  const available = frames.length > 0;
  byId("compare-empty").hidden = available;
  byId("compare-ready").hidden = !available;
  byId("frame-score").hidden = !available;
  byId("compare-empty").textContent = data.source_only ? "此任务只处理输入" : "留出帧渲染将在重建后显示";
  if (!available) {
    byId("compare-variant").hidden = true;
    return;
  }
  const modeKeys = Object.keys(data.repair?.modes || {});
  const refinedOutput = data.refinement?.output;
  if (refinedOutput) modeKeys.push("refined");
  const fingerprint = [data.id, frames.length, ...modeKeys, refinedOutput].join(":");
  if (readyFrames === fingerprint) return;
  readyFrames = fingerprint;
  const variant = byId("compare-variant");
  if (!modeKeys.includes(comparisonVariant)) comparisonVariant = "base";
  variant.hidden = !modeKeys.length;
  variant.replaceChildren(new Option("评测参考 / " + reconstructionName(data), "base"), ...modeKeys.map(
    (key) => new Option(key === "refined" ? reconstructionName(data) + " / 三维优化后" : reconstructionName(data) + " / Difix " + repairLabels[key], key),
  ));
  variant.value = comparisonVariant;
  byId("frame-list").replaceChildren(...frames.map((frame, index) => {
    const item = element("button", undefined, "frame-button");
    item.type = "button";
    const thumb = element("img");
    thumb.src = asset(data.id, "holdout/gt/" + frame.image);
    thumb.alt = "";
    thumb.loading = index > 5 ? "lazy" : "eager";
    item.append(thumb, element("span", "帧 " + frame.image.match(/\d+/)[0].replace(/^0+(?=\d)/, "")));
    item.addEventListener("click", () => showFrame(project, index));
    return item;
  }));
  showFrame(data, Math.min(frameIndex, frames.length - 1));
}

function setPreviewImage(id, src) {
  const image = byId(id);
  if (src && image.getAttribute("src") !== src) image.src = src;
}

function showLiveFrame(data) {
  const live = data.live || {};
  const frames = live.frames || [];
  const hasInit = Boolean(live.initial);
  const first = hasInit ? -1 : 0;
  liveIndex = Math.max(first, Math.min(liveIndex, frames.length - 1));
  const frame = frames[liveIndex];
  const camera = frame || hasInit ? live.camera : liveInputChoice || live.camera;
  byId("live-pictures").hidden = !camera;
  byId("live-empty").hidden = Boolean(camera);
  if (camera) setPreviewImage("live-input", asset(data.id, "scene/images/" + camera));
  byId("live-render-box").hidden = !(frame || hasInit);
  if (frame || hasInit) {
    setPreviewImage("live-render", asset(data.id, "progress/" + (frame?.image || "initial.jpg")));
  }
  byId("live-left-label").textContent = frame ? "固定机位 · 参考原图" : "输入图像";
  byId("live-right-label").textContent = frame ? reconstructionName(data) + " 中间渲染" : geometryName(data) + " 初始点云";
  byId("live-stage").textContent = frame ? `迭代 ${integer.format(frame.iteration)} / ${integer.format(live.total)}`
    : hasInit ? `${integer.format(live.initial)} 个初始点` : "输入阶段";
  byId("live-frame").textContent = frame ? `${integer.format(frame.gaussians)} 个高斯 · ${frame.elapsed_s.toFixed(1)} 秒`
    : geometryName(data) + " 初始化";
  const slider = byId("live-timeline");
  slider.min = first;
  slider.max = Math.max(first, frames.length - 1);
  slider.value = liveIndex;
  const canReplay = frames.length - first > 1;
  slider.disabled = !canReplay;
  byId("live-controls").hidden = !frames.length;
  const button = byId("live-follow");
  button.disabled = data.state === "running" ? followLive : !canReplay;
  button.textContent = data.state === "running" ? (followLive ? "跟随进度中" : "跟随进度")
    : livePlayback ? "暂停回放" : "播放过程";
}

function updateLive(data) {
  const live = data.live || {};
  const running = Boolean(data.live && data.state === "running" && !["difix", "difix3d"].includes(data.stage) && !data.source_only);
  const panel = byId("live-panel");
  panel.hidden = !(running || live.frames?.length);
  if (data.id !== liveProject || running !== liveWasRunning) {
    panel.open = running;
    liveProject = data.id;
    liveWasRunning = running;
  }
  if (panel.hidden) return;
  byId("live-status").textContent = running ? (stages.find(([key]) => key === data.stage)?.[1] || "重建中")
    : "查看固定机位从初始点云到训练结束的变化";
  const inputNames = live.inputs || [];
  const thumbnails = byId("live-inputs");
  thumbnails.hidden = Boolean(live.frames?.length || live.initial || !inputNames.length);
  const key = data.id + inputNames.join(",");
  if (!thumbnails.hidden && liveInputKey !== key) {
    liveInputKey = key;
    thumbnails.replaceChildren(...inputNames.map((name, index) => {
      const button = element("button", undefined, "frame-button");
      button.type = "button";
      const image = element("img");
      image.src = asset(data.id, "scene/images/" + name);
      image.alt = "";
      button.append(image);
      button.setAttribute("aria-label", "查看输入缩略图 " + (index + 1));
      button.addEventListener("click", () => {
        liveInputChoice = name;
        showLiveFrame(project);
      });
      return button;
    }));
  }
  if (followLive && live.frames?.length) liveIndex = live.frames.length - 1;
  showLiveFrame(data);
}

function updateRepair(data) {
  const repair = data.repair || {};
  byId("repair-panel").hidden = !repair.available;
  if (!repair.available) return;
  const running = data.stage === "difix" && data.state === "running";
  const completed = Object.entries(repair.modes || {});
  const { done = 0, total = 0 } = repair.progress || {};
  byId("repair-status").textContent = running ? (total ? `已修复 ${done} / ${total} 帧` : "正在加载本地 Difix 模型")
    : repair.error || (repair.state === "cancelled" ? "本次修复已停止" : repair.state === "interrupted" ? "本次修复已中断"
      : completed.length ? "在留出视角对比中切换修复版本" : "修复留出渲染帧");
  const repairForm = byId("repair-form");
  repairForm.hidden = showArchived;
  const bar = byId("repair-progress");
  bar.hidden = !running;
  bar.max = total || 1;
  if (total) bar.value = done;
  else bar.removeAttribute("value");
  const scores = byId("repair-metrics");
  scores.hidden = !completed.length;
  scores.textContent = completed.map(([key, result]) => `${repairLabels[key]} PSNR ${result.mean_psnr_db.toFixed(2)} dB`).join(" · ");
}

function updateRefinement(data) {
  const refinement = data.refinement || {};
  byId("refine-panel").hidden = !refinement.available;
  if (!refinement.available) return;
  const running = data.stage === "difix3d" && data.state === "running";
  const report = refinement.report || {};
  const { phase, done, total } = refinement.progress || {};
  const phaseText = { render: "渲染新视角", repair: "修复新视角", optimize: "优化高斯模型", evaluate: "评测新模型" }[phase];
  byId("refine-status").textContent = running ? (phaseText && total ? `${phaseText} ${done} / ${total}` : "准备三维优化")
    : refinement.error || (refinement.state === "cancelled" ? "本次优化已停止" : refinement.state === "interrupted" ? "本次优化已中断"
      : refinement.output ? "优化后模型已导出" : "用修复后的新视角继续优化已有模型");
  byId("refine-form").hidden = showArchived;
  const bar = byId("refine-progress");
  bar.hidden = !running;
  if (total) {
    bar.max = total;
    bar.value = done;
  } else bar.removeAttribute("value");
  const metrics = byId("refine-metrics");
  metrics.hidden = !refinement.output;
  if (refinement.output) {
    metrics.textContent = `留出 PSNR ${report.base_mean_psnr_db.toFixed(2)} → ${report.mean_psnr_db.toFixed(2)} dB · ${report.views} 个新视角 / ${report.steps} 步`;
  }
  byId("refine-viewer").hidden = !(refinement.output && data.model && data.state === "complete");
  byId("refine-sibr").hidden = !(refinement.output && data.sibr_available && data.state === "complete");
}

function graphic(tag, attrs) {
  const shape = document.createElementNS(svgNS, tag);
  Object.entries(attrs).forEach(([key, value]) => shape.setAttribute(key, value));
  return shape;
}

function updateTrack(data) {
  const plot = byId("track-plot");
  const cameras = data.trajectory;
  const available = cameras.length > 0;
  plot.toggleAttribute("hidden", !available);
  byId("track-legend").hidden = byId("track-count").hidden = !available;
  byId("track-empty").hidden = available;
  if (!available) return;
  byId("track-count").textContent = cameras.length + " 个机位";
  const grid = graphic("path", {
    d: "M 28 18 H 304 M 28 50 H 304 M 28 82 H 304 M 28 114 H 304 M 28 146 H 304 M 30 15 V 148 M 85 15 V 148 M 140 15 V 148 M 195 15 V 148 M 250 15 V 148 M 305 15 V 148",
    fill: "none", stroke: "#303a40", "stroke-width": 1,
  });
  const xs = cameras.map((camera) => camera.center[0]);
  const zs = cameras.map((camera) => camera.center[2]);
  const bounds = [xs, zs].map((axis) => axis.reduce((range, value) => [Math.min(range[0], value), Math.max(range[1], value)], [Infinity, -Infinity]));
  const ratio = Math.min(243 / Math.max(bounds[0][1] - bounds[0][0], .0001), 112 / Math.max(bounds[1][1] - bounds[1][0], .0001));
  const center = bounds.map(([start, end]) => (start + end) / 2);
  const points = cameras.map((camera, i) => [165 + (xs[i] - center[0]) * ratio, 83 - (zs[i] - center[1]) * ratio, camera]);
  const line = graphic("polyline", {
    points: points.map(([x, y]) => `${x},${y}`).join(" "), fill: "none", stroke: "#6fbdad",
    "stroke-width": 1.5, "stroke-linejoin": "round",
  });
  const marks = points.map(([x, y, camera], index) => {
    const held = camera.split === "holdout";
    const dot = graphic("circle", { cx: x, cy: y, r: index === 0 ? 4.5 : held ? 4 : 2.6,
      fill: held ? "#ffca8a" : "#8fe2c4", stroke: "#181f22", "stroke-width": .8 });
    const title = graphic("title", {});
    title.textContent = `${index + 1} · ${held ? "留出" : "训练"} · ${camera.image}`;
    dot.append(title);
    return dot;
  });
  plot.replaceChildren(grid, line, ...marks);
}

function updateOutputs(data) {
  const rows = [];
  if (data.state === "complete" && data.mode === "record") rows.push(["bag/metadata.yaml", "MCAP 录包信息"]);
  if (data.state === "complete" && (data.mode === "bag" || data.mode === "video")) {
    rows.push(["source/timestamps.csv", "导出时间戳"]);
    if (data.source.calibration) rows.push(["source/" + data.source.calibration, "相机标定"]);
  }
  if (data.model && data.state === "complete") rows.push([data.model, "高斯模型 PLY"]);
  if (data.trajectory_final) rows.push(["trajectory.csv", "相机轨迹 CSV"], ["trajectory.json", "完整相机参数"]);
  if (data.preview) rows.push(["preview.jpg", "并排预览 JPG"]);
  if (data.metrics.heldout_frames) rows.push(["metrics.json", "评测指标 JSON"]);
  if (data.pipeline?.version) rows.push(["pipeline.json", "算法配置 JSON"]);
  if (Object.keys(data.repair?.modes || {}).length) rows.push(["difix/report.json", "Difix 修复指标 JSON"]);
  if (data.refinement?.output) {
    const { output, report } = data.refinement;
    rows.push([output + "/" + report.model, "Difix 优化模型 PLY"], [output + "/report.json", "三维优化对比指标"]);
  }
  const content = rows.map(([file, label]) => {
    const link = element("a");
    link.href = asset(data.id, file) + "?download=1";
    link.download = "";
    link.append(element("strong", label), element("span", "下载 ↓"));
    return link;
  });
  if (data.mode === "record" && data.state === "complete") {
    const replay = element("button", "用此录包新建回放 →", "button secondary viewer-button");
    replay.type = "button";
    replay.disabled = Boolean(active);
    replay.addEventListener("click", () => {
      form.reset();
      form.elements.mode.value = "bag";
      form.elements.title.value = (data.title + " 回放").slice(0, 80);
      form.elements.bag.value = data.path;
      form.elements.imageTopic.value = data.image_topic;
      form.elements.infoTopic.value = data.info_topic;
      openDialog();
    });
    content.unshift(replay);
  }
  if (data.sibr_available && data.state === "complete" && data.model) {
    const launch = element("button", "SIBR 备用查看 ↗", "button secondary viewer-button");
    launch.type = "button";
    launch.addEventListener("click", async () => {
      launch.disabled = true;
      try {
        await request("/api/projects/" + data.id + "/viewer", {});
        launch.textContent = "已启动 SIBR ↗";
      } catch (error) {
        byId("job-error").hidden = false;
        byId("job-error").textContent = error.message;
      } finally {
        launch.disabled = false;
      }
    });
    content.unshift(launch);
  }
  if (data.model && data.state === "complete") {
    const launch = element("button", "打开内置三维查看器 ↗", "button primary model-viewer-button");
    launch.type = "button";
    launch.addEventListener("click", () => openModelViewer(data.id));
    content.unshift(launch);
  }
  if (!content.length) content.push(element("p", "任务生成的文件将在这里显示", "hint"));
  const path = element("p", data.path, "output-path");
  path.title = data.path;
  content.push(path);
  byId("output-list").replaceChildren(...content);
}

function defaultLog(data) {
  if (data.state !== "complete" || ["difix", "difix3d"].includes(data.stage)) return data.stage;
  return data.source_only ? "source" : "train";
}

async function updateLog(data) {
  const stage = logStage || defaultLog(data);
  const revision = ++logVersion;
  byId("log-stage").textContent = stages.find(([key]) => key === stage)[1];
  const response = await request("/api/projects/" + data.id + "/logs?stage=" + stage);
  if (revision !== logVersion || selected !== data.id) return;
  const pre = byId("log-output");
  const autoScroll = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 20;
  const value = response.log || "该阶段暂无日志。";
  if (pre.textContent !== value) {
    pre.textContent = value;
    if (autoScroll) pre.scrollTop = pre.scrollHeight;
  }
}

async function selectProject(id) {
  const changing = selected !== id;
  const version = ++selectionVersion;
  if (changing) {
    selected = id;
    logStage = "";
    frameIndex = 0;
    readyFrames = "";
    comparisonVariant = "base";
    liveIndex = 0;
    followLive = true;
    liveInputChoice = "";
    clearInterval(livePlayback);
    livePlayback = undefined;
    byId("wipe").value = 50;
    byId("compare-view").style.setProperty("--wipe", "50%");
    byId("log-output").textContent = "";
  }
  try {
    const data = await request("/api/projects/" + id);
    if (version !== selectionVersion) return;
    project = data;
    updateState(data);
    updateImageSize(data);
    updatePipeline(data);
    updateStats(data);
    updateLive(data);
    updateRepair(data);
    updateRefinement(data);
    updateComparison(data);
    updateTrack(data);
    updateOutputs(data);
    await updateLog(data);
  } catch {
    if (version === selectionVersion) connection(false);
  }
}

async function refresh() {
  try {
    const data = await request("/api/projects");
    const previous = active;
    active = data.active;
    connection(true);
    byId("new-job").disabled = Boolean(active);
    canArchive = Array.isArray(data.archived);
    const archived = canArchive ? data.archived : [];
    if (showArchived && !archived.length) showArchived = false;
    if (initialProject) {
      if (archived.some(item => item.id === initialProject)) {
        showArchived = true;
        selected = initialProject;
      } else if (data.projects.some(item => item.id === initialProject)) {
        selected = initialProject;
      }
      initialProject = null;
    }
    const visible = showArchived ? archived : data.projects;
    const label = showArchived ? "已移除记录" : "重建记录";
    byId("record-list-label").textContent = label;
    byId("project-list").setAttribute("aria-label", label);
    const toggle = byId("toggle-archive");
    toggle.hidden = !archived.length;
    toggle.textContent = showArchived ? "返回重建记录" : `已移除记录（${archived.length}）`;
    byId("record-workspace").hidden = !visible.length;
    byId("empty-records").hidden = Boolean(visible.length);
    if (!visible.length) {
      ++selectionVersion;
      selected = "";
      project = null;
    } else if (!visible.some((item) => item.id === selected)) {
      await selectProject(!showArchived && active ? active : visible[0].id);
    } else if (selected === active || selected === previous || selected !== project?.id) {
      await selectProject(selected);
    }
    byId("archive-record").hidden = !canArchive || !selected || active === selected;
    byId("repair-form").querySelectorAll("select, button").forEach((control) => control.disabled = Boolean(active));
    byId("refine-form").querySelectorAll("select, button, input").forEach((control) => control.disabled = Boolean(active));
    renderList(visible);
  } catch {
    connection(false);
  }
}

async function loadAlgorithms() {
  try {
    algorithmCatalog = await request("/api/algorithms");
    for (const name of ["preprocessing", "reconstruction", "repair"]) {
      const select = form.elements[name];
      const selected = select.value;
      const fallback = {preprocessing:"vggt", reconstruction:"fastgs", repair:"none"}[name];
      select.replaceChildren(...algorithmCatalog[name].map(item => {
        const option = new Option(item.name + (item.available ? "" : " · 环境未就绪"), item.id, item.id === fallback);
        option.disabled = !item.available;
        option.title = item.available ? item.description : item.missing.join("；");
        return option;
      }));
      const available = [...select.options].filter(option => !option.disabled);
      select.value = available.some(option => option.value === selected) ? selected
        : available.some(option => option.value === fallback) ? fallback : available[0]?.value || "";
    }
    changeMode();
  } catch (error) {
    byId("algorithm-summary").textContent = "算法环境检查失败：" + error.message;
  }
}

function updateAlgorithmSummary(visible) {
  const summary = byId("algorithm-summary");
  summary.hidden = !visible;
  byId("algorithm-config").hidden = !visible;
  if (!visible) return;
  const ids = ["preprocessing", "reconstruction", "repair"];
  const chosen = ids.map(key => form.elements[key].value);
  if (!algorithmCatalog) {
    summary.textContent = "正在检查算法运行环境…";
    return;
  }
  const selected = ids.map((key, index) => algorithmCatalog[key].find(item => item.id === chosen[index]));
  const unavailable = selected.find(item => !item?.available);
  summary.textContent = unavailable ? "所选算法环境未就绪" : selected.map(item => item.name).join(" → ");
  summary.title = selected.map(item => item?.description || "").join("\n");
}

function changeMode() {
  const data = new FormData(form);
  const mode = data.get("mode");
  const exportOnly = form.elements.sourceOnly.checked && ["bag", "video"].includes(mode);
  form.querySelectorAll("[data-modes]").forEach((label) => {
    const visible = label.dataset.modes.split(" ").includes(mode) && !(label.hasAttribute("data-training") && exportOnly)
      && (!label.dataset.algorithm || label.dataset.algorithm === form.elements.preprocessing.value)
      && (!label.dataset.repair || label.dataset.repair === form.elements.repair.value);
    label.hidden = !visible;
    label.querySelector("input, select").disabled = !visible;
  });
  updateAlgorithmSummary(mode !== "record" && !exportOnly);
  const hints = {
    bag: "路径在本机。旧录包如果没有 CameraInfo，请选填对应的标定文件。",
    images: "CSV 需要 filename 和 timestamp_ns 两列。输出会保存到工作台的任务目录。",
    video: "时间戳相对于视频起点。支持先抽帧检查，再将导出的图像和 CSV 送去重建。",
    record: "相机节点需自行启动。结束录制后，可用生成的 MCAP 目录新建回放任务。",
  };
  byId("mode-hint").textContent = hints[mode];
  byId("submit-job").textContent = mode === "record" ? "开始录制" : exportOnly ? "导出图像" : "开始重建";
}

byId("project-list").addEventListener("click", (event) => {
  const button = event.target.closest(".project-link");
  if (!button) return;
  byId("project-list").querySelectorAll("[aria-current]").forEach((item) => item.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
});
function openDialog() {
  byId("form-error").hidden = true;
  changeMode();
  dialog.showModal();
  loadAlgorithms();
}
byId("new-job").addEventListener("click", openDialog);
byId("toggle-archive").addEventListener("click", () => {
  showArchived = !showArchived;
  refresh();
});
byId("archive-record").addEventListener("click", async () => {
  const id = project.id;
  const archived = !showArchived;
  const button = byId("archive-record");
  button.disabled = true;
  try {
    await request("/api/projects/" + id + "/archive", {archived});
    if (!archived) {
      showArchived = false;
      await selectProject(id);
    }
    await refresh();
  } catch (error) {
    byId("job-error").hidden = false;
    byId("job-error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
["close-dialog", "cancel-dialog"].forEach((id) => byId(id).addEventListener("click", () => dialog.close()));
form.addEventListener("change", changeMode);
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const args = Object.fromEntries(new FormData(form));
  args.sourceOnly = args.sourceOnly === "on";
  const button = byId("submit-job");
  button.disabled = true;
  byId("form-error").hidden = true;
  try {
    const response = await request("/api/jobs", args);
    active = response.id;
    showArchived = false;
    dialog.close();
    form.reset();
    await selectProject(response.id);
    await refresh();
  } catch (error) {
    byId("form-error").textContent = error.message;
    byId("form-error").hidden = false;
  } finally {
    button.disabled = false;
  }
});
byId("stop-job").addEventListener("click", async () => {
  const button = byId("stop-job");
  button.disabled = true;
  try {
    await request("/api/jobs/" + project.id + "/stop", {});
    await refresh();
  } catch (error) {
    byId("job-error").hidden = false;
    byId("job-error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
byId("wipe").addEventListener("input", (event) => {
  byId("compare-view").style.setProperty("--wipe", event.target.value + "%");
});
byId("compare-variant").addEventListener("change", (event) => {
  comparisonVariant = event.target.value;
  showFrame(project, frameIndex);
});
byId("live-timeline").addEventListener("input", (event) => {
  followLive = false;
  clearInterval(livePlayback);
  livePlayback = undefined;
  liveIndex = Number(event.target.value);
  showLiveFrame(project);
});
byId("live-follow").addEventListener("click", () => {
  if (project.state === "running") {
    followLive = true;
    updateLive(project);
    return;
  }
  const frames = project.live.frames;
  if (livePlayback) {
    clearInterval(livePlayback);
    livePlayback = undefined;
  } else {
    followLive = false;
    liveIndex = project.live.initial ? -1 : 0;
    livePlayback = window.setInterval(() => {
      liveIndex += 1;
      if (liveIndex === frames.length - 1) {
        clearInterval(livePlayback);
        livePlayback = undefined;
      }
      showLiveFrame(project);
    }, 360);
  }
  showLiveFrame(project);
});
byId("repair-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    const id = project.id;
    await request("/api/projects/" + id + "/difix", { mode: form.elements.mode.value });
    active = id;
    logStage = "";
    await refresh();
  } catch (error) {
    byId("repair-status").textContent = error.message;
    button.disabled = Boolean(active);
  }
});
byId("refine-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const options = Object.fromEntries(new FormData(form));
  button.disabled = true;
  try {
    const id = project.id;
    await request("/api/projects/" + id + "/difix3d", options);
    active = id;
    logStage = "";
    await refresh();
  } catch (error) {
    byId("refine-status").textContent = error.message;
    button.disabled = Boolean(active);
  }
});
function openModelViewer(id, mode = "base") {
  location.assign("/viewer?" + new URLSearchParams({project: id, mode}));
}

byId("refine-viewer").addEventListener("click", () => openModelViewer(project.id, "refined"));
byId("refine-sibr").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await request("/api/projects/" + project.id + "/viewer-difix3d", {});
    byId("refine-status").textContent = "已启动 SIBR 优化后模型";
  } catch (error) {
    byId("refine-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

async function poll() {
  await refresh();
  window.setTimeout(poll, 1700);
}
poll();
