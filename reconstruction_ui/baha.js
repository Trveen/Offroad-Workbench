"use strict";
(() => {
  const local = document.body.hasAttribute("data-car");
  const el = key => byId("baha-" + key);
  const box = byId("baha"), session = el("session"), pos = el("position");
  const localFetch = ({op,...params}) => fetch("/"+op+"?"+new URLSearchParams(params),
    {method:"POST",headers:{"X-Baha-Client":"workbench"}});
  async function camera(data) {
    if (!local) return request("/api/camera", data);
    const result = await (await localFetch(data)).json();
    if (result.error && !result.sessions) throw Error(result.error);
    return result;
  }
  let state, recording, connecting = false, busy = false, exporting = false, playing = false;
  let clock, lastURL, key, fetching = false, generation = 0, poll;
  let lastFrame = 0, misses = 0;
  let stream, retryAt = 0;
  function disconnect() {
    if (!stream) return;
    stream.abort();
    stream = null;
  }
  async function live() {
    const ctl = stream = new AbortController(), signal = ctl.signal;
    let progress = performance.now(), started = false;
    const watch = setInterval(() => {
      if (performance.now() - progress > 5000) ctl.abort();
    }, 500);
    let reader;
    try {
      const response = await fetch("/api/camera", {
        method: "POST", signal,
        headers: {"Content-Type": "application/json", "X-Console-Token": token},
        body: JSON.stringify({op: "stream"})
      });
      if (!response.ok || !response.headers.get("content-type")?.startsWith("application/x-baha-jpeg"))
        throw Error("原始 JPEG 视频流未就绪");
      reader = response.body.getReader();
      let chunk = new Uint8Array(), offset = 0;
      async function readExact(size) {
        const output = new Uint8Array(size);
        let filled = 0;
        while (filled < size) {
          if (offset === chunk.length) {
            const {value, done} = await reader.read();
            if (done) throw Error("视频流结束");
            chunk = value;
            offset = 0;
          }
          const n = Math.min(size - filled, chunk.length - offset);
          output.set(chunk.subarray(offset, offset + n), filled);
          offset += n;
          filled += n;
        }
        return output;
      }
      while (!signal.aborted) {
        const header = await readExact(4);
        const size = new DataView(header.buffer).getUint32(0);
        if (size < 4 || size > 4 * 1024**2) throw Error("无效图像大小");
        const jpeg = await readExact(size);
        if (signal.aborted || stream !== ctl) break;
        const url = URL.createObjectURL(new Blob([jpeg], {type: "image/jpeg"}));
        const image = el("image");
        image.src = url;
        image.hidden = false;
        if (lastURL) URL.revokeObjectURL(lastURL);
        lastURL = url;
        started = true;
        progress = lastFrame = performance.now();
        el("empty").textContent = "";
        badge();
      }
    } catch (e) {
      if (!signal.aborted) console.warn("车载预览", e.message);
    } finally {
      clearInterval(watch);
      try { await reader?.cancel(); } catch {}
      if (stream === ctl) {
        disconnect();
        lastFrame = 0;
        retryAt = performance.now() + (started ? 500 : 1500);
        el("empty").textContent = "视频流中断，正在恢复预览…";
      }
    }
  }
  function clearPreview() {
    disconnect();
    retryAt = 0;
    lastFrame = 0;
    el("image").hidden = true;
    el("empty").textContent = "正在接收画面…";
  }
  function badge() {
    const age = lastFrame && (performance.now() - lastFrame)/1000;
    el("badge").textContent = (state?.demo ? "模拟 / " : "") +
      (current() ? "回看" : age >= 2 ? "上帧接收于 " + Math.floor(age) + " 秒前" : lastFrame ? "实时 · 原始 JPEG" : "实时");
  }
  const retry = document.createElement("button");
  retry.id = "baha-retry";
  retry.className = "button secondary";
  retry.textContent = "重新连接车端";
  retry.hidden = true;
  el("state").after(retry);
  const current = () => state?.sessions.find(s => s.id === session.value);
  function position() {
    el("time").textContent = Number(pos.value).toFixed(1) + " s";
  }
  function estimate() {
    const a = +el("in").value, b = +el("out").value, fps = +el("rate").value;
    const ok = current() && a >= 0 && b > a && b <= current().duration + .001 &&
      b-a <= 600 && fps >= .1 && fps <= 10;
    el("estimate").textContent = !session.value ? "" : ok ?
      ((b-a).toFixed(1) + " 秒 · 预计 " + Math.ceil((b-a)*fps) + " 帧") : "请选择录像范围内的片段";
    const count = Math.ceil((b-a)*fps);
    if (ok && (count < 12 || count > 600)) el("estimate").textContent += "（需 12～600 帧）";
    el("export").disabled = !ok || count < 12 || exporting;
  }
  function play(on) {
    playing = on;
    clock = performance.now() - Number(pos.value)*1000;
    el("play").textContent = on ? "暂停" : "播放";
  }
  function change() {
    play(false);
    generation++;
    key = null;
    clearPreview();
    pos.value = 0;
    el("in").value = 0;
    el("out").value = Math.min(20,Math.floor((current()?.duration || 0)*10)/10);
    el("error").textContent = "";
    position();
    render();
  }
  function render() {
    const rec = state?.sessions.find(s => s.id === state.active);
    recording = !!rec;
    if (!local) {
      retry.hidden = !connecting && !!state?.live;
      retry.disabled = busy || connecting;
      retry.textContent = connecting ? "正在启动四目相机…" : "重新连接车端";
    }
    el("open").textContent = rec ? "车载采集 · 录制中" : state ? "车载采集" : "车载采集 · 未连接";
    el("state").textContent = connecting ? "正在启动四目相机…" : !state ? "车端未连接" :
      (state.demo ? "模拟 · " : "") + (state.live ? "左目在线" : "等待左目图像") +
      (rec ? " · 已录 " + rec.duration.toFixed(1) + " s" : "");
    el("storage").textContent = state ? "车端剩余 " + state.free + " GiB  " + state.error : "";
    el("record").disabled = busy || !state || (!state.live && !rec);
    el("record").textContent = rec ? "停止录制" : "开始录制";
    el("record").classList.toggle("recording", recording);
    const item = current();
    pos.max = Math.floor((item?.duration || 0) * 10) / 10;
    for (const control of [pos,el("play"),el("mark-in"),el("mark-out"),el("in"),el("out"),el("rate")])
      control.disabled = !item || exporting;
    session.disabled = exporting;
    badge();
    if ((item || state?.live) && !lastFrame) el("empty").textContent = "正在接收画面…";
    if (!item && !state?.live && (state || !stream || misses >= 3)) {
      disconnect();
      lastFrame = 0;
      el("image").hidden = true;
      el("empty").textContent = connecting ? "正在启动相机，请稍候…" : state ? "等待左目图像，或点击重新连接车端" : "点击重新连接车端启动四目相机";
    }
    estimate();
  }
  async function update(op="status") {
    if (busy && op === "status") return;
    if (busy) {
      el("record").disabled = true;
      setTimeout(() => update(op), 100);
      return;
    }
    if (op !== "status") el("record").disabled = true;
    busy = true;
    const before = state?.active;
    try {
      state = await camera({op});
      if (state.demo && stream) clearPreview();
      misses = 0;
      retry.hidden = true;
      const ids = state.sessions.map(s => s.id);
      if (ids.join() !== Array.from(session.options).slice(1).map(o=>o.value).join()) {
        const old = session.value;
        session.replaceChildren(new Option("实时画面",""), ...ids.map(id => new Option(id.slice(0,15),id)));
        session.value = ids.includes(old) ? old : "";
      }
      if (op === "stop" && ids.includes(before)) { session.value = before; change(); }
      if (op === "start") { session.value = ""; change(); }
    } catch (e) {
      if (!local && op === "status" && ++misses < 3) {
        retry.hidden = !!state;
        return;
      }
      state = null;
      if (!local) {
        clearInterval(poll);
        generation++;
        play(false);
        retry.hidden = false;
      }
      if (op !== "status") el("error").textContent = e.message;
    } finally {
      busy = false;
      render();
    }
  }
  async function preview() {
    if (!box.open || fetching || !state || (!session.value && !state.live)) return;
    if (stream) return;
    if (!local && !session.value && !state.demo && performance.now() >= retryAt) {
      live();
      return;
    }
    if (playing) {
      pos.value = (performance.now()-clock)/1000;
      if (+pos.value >= +pos.max - .05) play(false);
      position();
    }
    const id = session.value, start = pos.value, k = id + "/" + start, g = generation;
    if (id && key === k) return;
    fetching = true;
    try {
      const response = local ? await localFetch({op:"frame",id,start}) : await fetch("/api/camera", {method:"POST",
        headers:{"Content-Type":"application/json","X-Console-Token":token},
        body:JSON.stringify({op:"frame",id,start})});
      if (!response.ok) throw Error("无法读取画面");
      const blob = await response.blob();
      if (!box.open || g !== generation || id !== session.value || (id && pos.value !== start)) return;
      key = k;
      if (lastURL) URL.revokeObjectURL(lastURL);
      el("image").src = lastURL = URL.createObjectURL(blob);
      el("image").hidden = false;
      lastFrame = performance.now();
      badge();
    } catch {
      if (g !== generation) return;
      key = null;
      if (lastFrame && !id) return;
      el("image").hidden = true;
      el("empty").textContent = "画面暂不可用，正在重连";
    } finally { fetching = false; }
  }
  el("open").onclick = () => {
    box.showModal();
    connect();
  };
  retry.onclick = () => connect(!local);
  async function connect(startCamera = false) {
    if (busy || connecting) return;
    clearInterval(poll);
    retry.hidden = true;
    misses = 0;
    el("error").textContent = "";
    clearPreview();
    el("state").textContent = "正在连接车端…";
    key = null;
    connecting = startCamera;
    render();
    try {
      await update(startCamera ? "connect" : "status");
    } finally {
      connecting = false;
      render();
      if (box.open) poll = setInterval(update,local ? 1200 : 3500);
    }
  }
  setInterval(() => { if (box.open) badge(); }, 1000);
  setInterval(preview,160);
  el("close").onclick = () => box.close();
  box.onclose = () => { disconnect(); generation++; clearInterval(poll); play(false); };
  el("record").onclick = () => update(recording ? "stop" : "start");
  session.onchange = change;
  pos.oninput = () => { play(false); position(); };
  el("play").onclick = () => {
    if (!playing && +pos.value >= +pos.max-.05) pos.value = 0;
    play(!playing);
  };
  for (const tag of ["in","out"]) el("mark-"+tag).onclick = () => {
    el(tag).value = pos.value; estimate();
  };
  for (const tag of ["in","out","rate"]) el(tag).oninput = estimate;
  el("export").onclick = async () => {
    const id = session.value;
    play(false);
    exporting = true;
    render();
    el("error").textContent = "";
    el("export").textContent = local ? "正在打包…" : "正在传输原帧…";
    try {
      const result = await camera({op:local ? "export" : "clip",id,start:+el("in").value,end:+el("out").value,fps:+el("rate").value});
      if (local) {
        el("saved").textContent = "已导出 "+result.frames+" 帧至 "+result.path;
        return;
      }
      form.reset();
      form.elements.mode.value = "images";
      form.elements.title.value = (state?.demo ? "模拟" : "巴哈左目") + " " + id.slice(0,15) + " · " + result.frames + " 帧";
      form.elements.images.value = result.images;
      form.elements.timestamps.value = result.timestamps;
      box.close();
      openDialog();
    } catch(e) { el("error").textContent = e.message; }
    finally { exporting = false; el("export").textContent = local ? "导出选段 ZIP" : "导入选段并配置重建"; render(); }
  };
})();
