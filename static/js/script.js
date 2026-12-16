(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = { mode: "rgb", file: null, stream: null };

  const RGB_OK = [".jpg", ".jpeg", ".png"];
  const MULTI_OK = [".png", ".jpg", ".jpeg"];
  const PREVIEWABLE = [".jpg", ".jpeg", ".png"];

  const ext = (name) => (name.lastIndexOf(".") >= 0 ? name.slice(name.lastIndexOf(".")).toLowerCase() : "");
  const fmtSize = (b) => (b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(1) + " KB" : (b / 1048576).toFixed(2) + " MB");

  // ---------- Tab ----------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t === btn);
        t.setAttribute("aria-selected", t === btn ? "true" : "false");
      });
      state.mode = btn.dataset.tab;
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      $("tab-" + state.mode).classList.add("active");
      if (state.mode !== "rgb") stopCamera();
      resetInput();
      showOnly("empty");
    });
  });

  // ---------- Sumber RGB: unggah / kamera ----------
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === chip));
      const cam = chip.dataset.source === "camera";
      $("rgb-upload").hidden = cam;
      $("rgb-camera").hidden = !cam;
      if (!cam) stopCamera();
    });
  });

  // ---------- Pemilihan berkas ----------
  function setFile(file) {
    const allowed = state.mode === "rgb" ? RGB_OK : MULTI_OK;
    if (!allowed.includes(ext(file.name))) {
      showError("Format " + (ext(file.name) || "(tanpa ekstensi)") + " tidak didukung. Gunakan: " + allowed.join(", "));
      return;
    }
    state.file = file;
    $("btn-predict").disabled = false;
    showOnly("empty");

    if (state.mode === "rgb") {
      const url = URL.createObjectURL(file);
      $("img-rgb").src = url;
      $("meta-rgb").textContent = file.name + " · " + fmtSize(file.size);
      $("preview-rgb").hidden = false;
    } else {
      $("preview-multi").hidden = false;
      if (PREVIEWABLE.includes(ext(file.name))) {
        $("img-multi").src = URL.createObjectURL(file);
        $("img-multi").hidden = false;
        $("card-multi").hidden = true;
      } else {
        $("img-multi").hidden = true;
        $("card-multi").hidden = false;
      }
      $("fc-name").textContent = file.name;
      $("fc-size").textContent = fmtSize(file.size) + " · " + ext(file.name);
    }
  }

  function bindDropzone(zoneId, inputId) {
    const zone = $(zoneId), input = $(inputId);
    input.addEventListener("change", () => { if (input.files[0]) setFile(input.files[0]); });
    ["dragenter", "dragover"].forEach((ev) =>
      zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("dragover"); }));
    ["dragleave", "drop"].forEach((ev) =>
      zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("dragover"); }));
    zone.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files[0];
      if (f) setFile(f);
    });
  }
  bindDropzone("drop-rgb", "file-rgb");
  bindDropzone("drop-multi", "file-multi");

  // ---------- Kamera (WebRTC) ----------
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("camera-msg").textContent = "Peramban tidak mendukung akses kamera.";
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      $("video").srcObject = state.stream;
      document.querySelector(".camera-box").classList.add("live");
      $("btn-camera-capture").disabled = false;
    } catch (err) {
      $("camera-msg").textContent = "Kamera tidak dapat diakses: " + err.message;
    }
  }

  function stopCamera() {
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    $("video").srcObject = null;
    $("btn-camera-capture").disabled = true;
    const box = document.querySelector(".camera-box");
    if (box) box.classList.remove("live");
    $("camera-msg").textContent = "Kamera belum aktif.";
  }

  $("btn-camera-start").addEventListener("click", startCamera);
  $("btn-camera-capture").addEventListener("click", () => {
    const v = $("video");
    if (!v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((blob) => {
      if (blob) setFile(new File([blob], "kamera_" + Date.now() + ".jpg", { type: "image/jpeg" }));
    }, "image/jpeg", 0.92);
  });

  // ---------- Prediksi ----------
  function showOnly(which) {
    $("result-empty").hidden = which !== "empty";
    $("result-loading").hidden = which !== "loading";
    $("result-error").hidden = which !== "error";
    $("result-box").hidden = which !== "result";
    $("multi-box").hidden = which !== "multi";
  }

  function showError(msg) {
    $("result-error").textContent = msg;
    showOnly("error");
  }

  $("btn-predict").addEventListener("click", async () => {
    if (!state.file) return;
    const fd = new FormData();
    fd.append("image", state.file, state.file.name);
    fd.append("mode", state.mode);
    $("btn-predict").disabled = true;
    showOnly("loading");
    try {
      const res = await fetch("/predict", { method: "POST", body: fd });
      const text = await res.text();
      let data;
      try {
        data = JSON.parse(text);
      } catch (e) {
        console.error(text);
        throw new Error("Server gagal memproses (HTTP " + res.status + "). Cek log server.");
      }
      if (!res.ok) throw new Error(data.error || "Terjadi kesalahan pada server.");
      if (data.mode === "multispektral") renderMulti(data);
      else renderResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      $("btn-predict").disabled = false;
    }
  });

  function renderResult(d) {
    const badge = $("badge");
    badge.textContent = d.label;
    badge.className = "badge " + d.class_key;
    $("confidence").textContent = d.confidence.toFixed(2) + "%";
    $("inference").textContent = d.inference_ms.toFixed(2) + " ms";
    $("reco-text").textContent = d.recommendation;

    const bars = $("bars");
    bars.innerHTML = "";
    d.probabilities.forEach((p) => {
      const item = document.createElement("div");
      item.innerHTML =
        '<div class="bar-head"><span></span><strong></strong></div>' +
        '<div class="bar-track"><div class="bar-fill ' + p.key + '"></div></div>';
      item.querySelector("span").textContent = p.label;
      item.querySelector("strong").textContent = p.value.toFixed(2) + "%";
      bars.appendChild(item);
      requestAnimationFrame(() => { item.querySelector(".bar-fill").style.width = p.value + "%"; });
    });
    showOnly("result");
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function renderMulti(d) {
    const box = $("multi-results");
    box.replaceChildren();
    [["Kematangan", d.ripeness], ["Kemanisan", d.sweetness]].forEach(([title, r]) => {
      const card = el("div", "multi-card");
      card.appendChild(el("p", "label", title));
      if (!r) {
        card.appendChild(el("p", "hint", "Model belum tersedia."));
        box.appendChild(card);
        return;
      }
      card.appendChild(el("strong", "multi-value", r.label));
      card.appendChild(el("p", "hint", "Confidence " + r.confidence.toFixed(2) + "%"));
      const bars = el("div", "bars");
      r.probabilities.forEach((p) => {
        const item = el("div");
        const head = el("div", "bar-head");
        head.append(el("span", "", p.label), el("strong", "", p.value.toFixed(2) + "%"));
        const track = el("div", "bar-track");
        const fill = el("div", "bar-fill multi");
        track.appendChild(fill);
        item.append(head, track);
        bars.appendChild(item);
        requestAnimationFrame(() => { fill.style.width = p.value + "%"; });
      });
      card.appendChild(bars);
      box.appendChild(card);
    });
    $("multi-time").textContent = "Waktu inferensi " + d.inference_ms.toFixed(2) + " ms";
    showOnly("multi");
  }

  // ---------- Reset ----------
  function resetInput() {
    state.file = null;
    ["file-rgb", "file-multi"].forEach((id) => { $(id).value = ""; });
    $("preview-rgb").hidden = true;
    $("preview-multi").hidden = true;
    $("btn-predict").disabled = true;
  }
  $("btn-reset").addEventListener("click", () => { resetInput(); showOnly("empty"); });

  window.addEventListener("beforeunload", stopCamera);
})();
