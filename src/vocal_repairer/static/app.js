(() => {
  "use strict";

  const t = (text) => window.VRLocale.t(text);
  const TRACKS = [
    { role: "original_vocal", label: "Original Vocal", color: "#71e7c5" },
    { role: "current_cover", label: "Current Cover", color: "#ab93ff" },
    { role: "reference_voice", label: "Reference Voice", color: "#f2bd69" },
  ];

  const API = "/api";
  const PROJECT_STORAGE_KEY = "vocal-repairer.active-project";
  const MAX_WAVEFORM_POINTS = 10_000;
  const MIN_DRAG_PIXELS = 3;

  const state = {
    token: null,
    projects: [],
    project: null,
    waveforms: new Map(),
    candidateWaveforms: new Map(),
    activeRepairId: null,
    activeCandidateId: null,
    reviewSelectionId: null,
    reviewMode: false,
    selection: null,
    selectionSourceRole: null,
    selectionBinding: null,
    timebaseReadiness: null,
    readinessGeneration: 0,
    spanOverride: null,
    drag: null,
    alignmentDrag: null,
    alignmentBusy: false,
    alignmentEditMode: false,
    alignmentDraftOffsetSamples: null,
    alignmentConfirmed: false,
    view: { zoom: 1, startSample: 0, endSample: 0 },
    playheadSample: 0,
    playbackStartSample: 0,
    auditionMode: "A",
    contextAudio: null,
    contextBusy: false,
    volumeDraft: null,
    volumeBusy: false,
    volumeGeneration: 0,
    volumeTimer: null,
    monitorRole: "current_cover",
    audio: null,
    playbackAbort: null,
    playing: false,
    playbackGeneration: 0,
    playbackEndSample: 0,
    animationFrame: 0,
    busyCount: 0,
    waveformGeneration: 0,
    audioContext: null,
    vevo2Enabled: false,
    vevo2Busy: false,
    vevo2CaseKey: null,
  };

  const $ = (id) => document.getElementById(id);
  const elements = {};

  class ApiError extends Error {
    constructor(message, code = "HTTP_ERROR", status = 0, details = {}) {
      super(message);
      this.name = "ApiError";
      this.code = code;
      this.status = status;
      this.details = details;
    }
  }

  document.addEventListener("DOMContentLoaded", init);

  async function init() {
    collectElements();
    bindEvents();
    bindOverlayPreview();
    elements.candidateImportZone.setAttribute("role", "button");
    document.addEventListener("vr-language-change", () => {
      if (!state.project) elements.projectTitle.textContent = t("未選択");
      renderProjectOptions();
      elements.projectSelect.value = state.project?.project_id || "";
      renderProject();
      if (elements.connectionBadge.dataset.state === "offline") setConnectionState("offline", t("API未接続"));
      if (elements.statusMessage.dataset.state !== "busy" && elements.statusMessage.dataset.state !== "error") {
        setStatus(state.project ? state.project.name : t("新規プロジェクトを作成してください。"));
      }
    });
    installResizeObserver();
    drawAll();

    try {
      await refreshSession();
      await loadProjectList();
      setConnectionState("online", "Local API");
    } catch (error) {
      handleError(error, t("ローカルAPIへ接続できません"));
      setConnectionState("offline", t("API未接続"));
    }
  }

  function bindOverlayPreview() {
    const form = $("overlayForm"), audio = $("overlayAudio"), status = $("overlayStatus");
    const redrawOverlay = bindOverlayWaveforms();
    const syncAttenuation = () => {
      ["overlayAttStart", "overlayAttEnd", "overlayTargetGain"].forEach((id) => {
        $(id).disabled = !$("overlayAttenuate").checked;
        $(id).required = $("overlayAttenuate").checked;
      });
    };
    const clearPreview = () => {
      audio.pause(); audio.removeAttribute("src"); audio.load(); audio.hidden = true;
      $("overlayDownload").hidden = true; $("overlayDownload").removeAttribute("href");
      status.textContent = t("入力変更後はPreviewを再生成してください。Candidate未登録。");
    };
    form.addEventListener("input", clearPreview);
    $("overlayAttenuate").addEventListener("change", syncAttenuation);
    $("overlayExample").addEventListener("click", () => {
      clearPreview();
      Object.entries({overlayStart: 15096, overlayEnd: 31132, overlayPlacement: 13975,
        overlayAttStart: 22707, overlayAttEnd: 30011, overlaySourceGain: 1,
        overlayTargetGain: -50}).forEach(([id, value]) => { $(id).value = value; });
      $("overlayAttenuate").checked = true; syncAttenuation(); redrawOverlay();
    });
    audio.addEventListener("play", () => stopPlayback(false));
    audio.addEventListener("error", () => { status.textContent = t("Previewの再生に失敗しました。保存先と接続を確認してください。"); });
    const number = (id, integer = false) => {
      const text = $(id).value.trim(), value = Number(text);
      if (!text || !Number.isFinite(value) || (integer && (!Number.isSafeInteger(value) || value < 0))) {
        throw new Error(t(`${id}: 有効な${integer ? "非負整数sample" : "数値"}を入力してください`));
      }
      return value;
    };
    const readBase64 = (file) => new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(new Error(t("WAVファイルを読み込めません")));
      reader.readAsDataURL(file);
    });
    form.addEventListener("submit", async (event) => {
      event.preventDefault(); clearPreview();
      const controls = [...form.elements];
      try {
        const projectId = state.project?.project_id;
        if (!projectId) throw new Error(t("Current Coverを読み込んだProjectを選択してください"));
        const requireSameProject = () => {
          if (state.project?.project_id !== projectId) throw new Error(t("Projectが切り替わりました。Previewを再実行してください"));
        };
        const source = $("overlaySource").files[0], target = $("overlayTarget").files[0];
        if (!source || !target) throw new Error(t("SOURCE / TARGET WAVを選択してください"));
        if (source.size + target.size > 47 * 1024 * 1024) throw new Error(t("Preview入力は合計47 MiB以下にしてください"));
        const body = {source_start_sample: number("overlayStart", true), source_end_sample: number("overlayEnd", true),
          placement_sample: number("overlayPlacement", true), source_gain_db: number("overlaySourceGain"),
          target_gain_db: $("overlayAttenuate").checked ? number("overlayTargetGain") : 0,
          attenuation_span: $("overlayAttenuate").checked ? {
            start_sample: number("overlayAttStart", true), end_sample: number("overlayAttEnd", true)} : null};
        if (body.source_start_sample >= body.source_end_sample || (body.attenuation_span &&
          body.attenuation_span.start_sample >= body.attenuation_span.end_sample)) throw new Error(t("startはend未満にしてください"));
        controls.forEach((control) => { control.disabled = true; });
        status.textContent = t("Preview生成中（無変換・Candidate未登録）…");
        [body.source_wav, body.target_wav] = await Promise.all([readBase64(source), readBase64(target)]);
        requireSameProject();
        const prepared = await request(`${API}/projects/${encodeURIComponent(projectId)}/repairs/prepare-overlay`,
          {method: "POST", json: {source_start_sample: body.source_start_sample,
            source_end_sample: body.source_end_sample, placement_sample: body.placement_sample,
            attenuation_span: body.attenuation_span}});
        requireSameProject();
        if (prepared.project_id !== projectId || !prepared.repair_id ||
            !Number.isSafeInteger(prepared.document_revision) || !prepared.head_revision_id) {
          throw new Error(t("Repair準備の応答が不正です"));
        }
        // Refresh the repair list/history even if the subsequent Preview fails.
        const project = await request(`${API}/projects/${encodeURIComponent(projectId)}`);
        requireSameProject();
        if (project.project_id !== projectId) throw new Error(t("Project応答が一致しません"));
        applyProject(project);
        if (project.document_revision !== prepared.document_revision ||
            project.history_state?.head_revision_id !== prepared.head_revision_id) {
          throw new Error(t("Repair準備後にProjectが変更されました。Previewを再実行してください"));
        }
        Object.assign(body, {project_id: projectId, document_revision: prepared.document_revision,
          head_revision_id: prepared.head_revision_id, repair_id: prepared.repair_id});
        const result = await request(`${API}/overlay-previews`, {method: "POST", json: body});
        requireSameProject();
        if (result.provenance_recorded !== true) throw new Error(t("生成時provenanceを確認できません。Previewは表示しません"));
        audio.src = result.audio_url; audio.hidden = false;
        $("overlayDownload").href = result.audio_url; $("overlayDownload").hidden = false;
        status.textContent = t(`実際に聴くファイル：${result.path}\n${result.sample_rate} Hz / ${result.channels} ch / ${result.samples} samples\nCandidate未登録・未採用`);
      } catch (error) {
        status.textContent = t(`Preview未生成：${error.message}`);
      } finally {
        controls.forEach((control) => { control.disabled = false; }); syncAttenuation();
      }
    });
    syncAttenuation();
  }

  // Display-only PCM16 reader: no AudioContext decoding (which may resample).
  function overlayWaveData(buffer) {
    const view = new DataView(buffer);
    const tag = (offset) => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
    if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error(t("PCM16 WAVが必要です"));
    const limit = view.getUint32(4, true) + 8;
    if (limit > buffer.byteLength) throw new Error(t("WAVが途中で切れています"));
    let format, data;
    for (let offset = 12; offset + 8 <= limit;) {
      const size = view.getUint32(offset + 4, true), start = offset + 8;
      if (start + size > limit) throw new Error(t("WAV chunkが範囲外です"));
      if (tag(offset) === "fmt " && size >= 16) format = {
        codec: view.getUint16(start, true), channels: view.getUint16(start + 2, true),
        rate: view.getUint32(start + 4, true), block: view.getUint16(start + 12, true), bits: view.getUint16(start + 14, true)};
      if (tag(offset) === "data" && !data) data = {start, size};
      offset = start + size + (size % 2);
    }
    if (!format || !data || format.codec !== 1 || format.bits !== 16 || ![1, 2].includes(format.channels) ||
      !format.rate || format.block !== format.channels * 2 || data.size % format.block) throw new Error(t("波形表示はmono/stereo PCM16 WAVのみ対応です（無変換）"));
    const count = data.size / format.block, peaks = [], buckets = Math.min(count, 2000);
    for (let bucket = 0; bucket < buckets; bucket++) {
      let low = 32767, high = -32768;
      for (let frame = Math.floor(bucket * count / buckets); frame < Math.floor((bucket + 1) * count / buckets); frame++) {
        for (let channel = 0; channel < format.channels; channel++) {
          const value = view.getInt16(data.start + frame * format.block + channel * 2, true);
          low = Math.min(low, value); high = Math.max(high, value);
        }
      }
      peaks.push([low / 32768, high / 32768]);
    }
    return {count, rate: format.rate, channels: format.channels, peaks};
  }

  function overlaySampleAt(clientX, left, width, count) {
    return Math.round(Math.max(0, Math.min(1, (clientX - left) / Math.max(1, width))) * count);
  }

  function overlaySelection(mode, first, last) {
    if (mode === "placement") return {overlayPlacement: last};
    const [start, end] = [Math.min(first, last), Math.max(first, last)];
    return mode === "source" ? {overlayStart: start, overlayEnd: end} : {overlayAttStart: start, overlayAttEnd: end};
  }

  function bindOverlayWaveforms() {
    const form = $("overlayForm"), waves = new Map();
    const redraw = () => {
      for (const role of ["Source", "Target"]) {
        const canvas = $(`overlay${role}Wave`), wave = waves.get(role);
        const {context: ctx, width, height} = prepareCanvas(canvas);
        if (!wave) continue;
        const x = (sample) => sample / Math.max(1, wave.count) * width;
        const shade = (startId, endId, color) => {
          if (!$(startId).value || !$(endId).value) return;
          const start = Number($(startId).value), end = Number($(endId).value);
          if (!Number.isFinite(start) || !Number.isFinite(end) || start >= end) return;
          ctx.fillStyle = color; ctx.fillRect(x(start), 0, x(end) - x(start), height - 20);
        };
        if (role === "Source") shade("overlayStart", "overlayEnd", "#244c65");
        else {
          if ($("overlayAttenuate").checked) shade("overlayAttStart", "overlayAttEnd", "#60412d");
          const placement = Number($("overlayPlacement").value);
          if ($("overlayPlacement").value && Number.isFinite(placement)) {
            ctx.fillStyle = "#ffd576"; ctx.fillRect(Math.min(width - 1, x(placement)), 0, 2, height - 20);
          }
        }
        ctx.strokeStyle = "#ab93ff"; ctx.beginPath();
        wave.peaks.forEach(([low, high], i) => {
          const px = i / wave.peaks.length * width;
          ctx.moveTo(px, 40 - high * 36); ctx.lineTo(px, 40 - low * 36);
        });
        ctx.stroke(); ctx.fillStyle = "#dce3ee"; ctx.font = "11px sans-serif";
        ctx.textAlign = "left"; ctx.fillText("0", 0, height - 3);
        ctx.textAlign = "right"; ctx.fillText(`${wave.count} samples`, width, height - 3);
      }
    };
    for (const role of ["Source", "Target"]) {
      const input = $(`overlay${role}`), canvas = $(`overlay${role}Wave`), info = $(`overlay${role}Info`);
      let generation = 0, drag = null;
      input.addEventListener("change", async () => {
        const version = ++generation, file = input.files[0];
        drag = null; waves.delete(role); redraw(); info.textContent = t("波形読込中…");
        if (!file) { info.textContent = t("WAV未選択"); return; }
        try {
          if (file.size > 47 * 1024 * 1024) throw new Error(t("47 MiB以下のWAVを指定してください"));
          const wave = overlayWaveData(await file.arrayBuffer());
          if (version !== generation) return;
          waves.set(role, wave); info.textContent = t(`${file.name}: ${wave.rate} Hz / ${wave.channels} ch / ${wave.count} samples（全体・自動選択なし）`); redraw();
        } catch (error) { if (version === generation) info.textContent = error.message; }
      });
      const sample = (event) => {
        const rect = canvas.getBoundingClientRect();
        return overlaySampleAt(event.clientX, rect.left, rect.width, waves.get(role).count);
      };
      canvas.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || !waves.get(role)?.count || $("overlayGenerate").disabled) return;
        event.preventDefault();
        drag = {id: event.pointerId, first: sample(event), mode: role === "Source" ? "source" : $("overlayWaveMode").value};
        canvas.setPointerCapture(event.pointerId);
      });
      canvas.addEventListener("pointerup", (event) => {
        if (!drag || drag.id !== event.pointerId) return;
        const values = overlaySelection(drag.mode, drag.first, sample(event));
        if (drag.mode === "attenuation") {
          $("overlayAttenuate").checked = true;
          $("overlayAttenuate").dispatchEvent(new Event("change", {bubbles: true}));
        }
        Object.entries(values).forEach(([id, value]) => { $(id).value = value; });
        drag = null; canvas.releasePointerCapture(event.pointerId);
        form.dispatchEvent(new Event("input", {bubbles: true}));
      });
      canvas.addEventListener("pointercancel", () => { drag = null; });
      new ResizeObserver(redraw).observe(canvas);
    }
    form.addEventListener("input", redraw);
    form.addEventListener("change", redraw);
    return redraw;
  }

  function collectElements() {
    const ids = [
      "projectSelect", "newProjectButton", "connectionBadge", "undoButton", "redoButton",
      "fullTrackReadiness", "createSessionRepairButton", "sessionVevo2LocalProfile", "sessionRepairAvailability",
      "selectionSourceLabel", "useCurrentCoverSelectionButton", "contextAvailability",
      "fullExportButton", "projectTitle", "projectDirtyBadge", "sampleRateValue",
      "projectLengthValue", "revisionValue", "repairCountBadge", "repairList",
      "playButton", "stopButton", "auditionAButton", "auditionBButton", "contextAButton", "contextBButton", "timeDisplay",
      "auditionALabel", "auditionBLabel",
      "candidateVolumePanel", "candidateVolumeDb", "candidateVolumeRange", "candidateVolumeDown",
      "candidateVolumeUp", "candidateVolumeAuto", "candidateVolumeReset", "candidateVolumePlay",
      "candidateVolumeSave", "candidateVolumeStatus",
      "sampleDisplay", "zoomRange", "zoomOutput", "zoomInButton", "zoomOutButton", "fitSelectionButton", "fitButton", "selectionDuration",
      "alignmentGrip", "alignmentBadge", "alignmentExact", "alignmentHelp", "alignmentState",
      "alignmentSampleForm", "alignmentSamples", "alignmentApply", "alignmentReset",
      "alignmentStart", "alignmentConfirm", "alignmentCancel", "alignmentExit",
      "selectionSamples", "rulerCanvas", "timelineViewport", "timelineScroll",
      "viewStartLabel", "viewEndLabel", "playhead", "candidatePreviewCanvas",
      "activeCandidateName", "candidateStatusLabel", "inspectorStateBadge",
      "selectAtPlayhead", "clearSelectionButton", "semanticStartInput", "semanticEndInput",
      "renderContextInput", "blendMarginInput", "renderSpanValue", "blendSpanValue",
      "semanticSpanValue", "repairLabelInput", "issueTypeSelect", "targetTextInput",
      "createRepairButton", "createClipButton", "candidateCountBadge",
      "candidateImportZone", "candidateFileInput", "candidateList",
      "qualityWorkflowButton", "qualityStateBadge", "qualityOverview", "rankingStatusLabel",
      "evaluatorStatusLabel", "evaluatorEvidenceLabel", "humanReviewPanel", "humanReviewStatusBadge",
      "humanReviewQuestion", "blindReviewList", "completeReviewButton",
      "benchmarkButton", "benchmarkStatusLabel", "adoptCandidateButton",
      "selectionExportButton", "statusMessage", "audioStateLabel",
      "newProjectDialog", "newProjectForm", "newProjectName", "newProjectSampleRate",
      "confirmProjectButton", "toastRegion",
      "vevo2MethodInput", "vevo2Panel", "vevo2RuntimeStatus", "vevo2GuideSource",
      "vevo2TargetSource", "vevo2FullRenderButton", "vevo2OffsetInput", "vevo2OffsetHelp",
      "vevo2AlignmentConfirmed", "vevo2TargetConfirmed", "vevo2ExperimentConfirmed",
      "vevo2ValidationMessage", "generateVevo2Button",
    ];
    for (const id of ids) elements[id] = $(id);

    elements.canvases = new Map(
      TRACKS.map(({ role }) => [role, $(`${role}Canvas`)])
    );
    elements.fileInputs = new Map(
      TRACKS.map(({ role }) => [role, $(`${role}File`)])
    );
  }

  function bindEvents() {
    elements.newProjectButton.addEventListener("click", openNewProjectDialog);
    document.querySelectorAll("[data-close-dialog]").forEach((button) => {
      button.addEventListener("click", () => elements.newProjectDialog.close());
    });
    elements.newProjectForm.addEventListener("submit", createProject);
    elements.projectSelect.addEventListener("change", () => {
      if (elements.projectSelect.value) loadProject(elements.projectSelect.value);
    });

    document.querySelectorAll("[data-upload-role]").forEach((button) => {
      button.addEventListener("click", () => openTrackPicker(button.dataset.uploadRole));
    });
    document.querySelectorAll("[data-empty-role]").forEach((empty) => {
      empty.addEventListener("click", () => openTrackPicker(empty.dataset.emptyRole));
    });
    for (const [role, input] of elements.fileInputs) {
      input.addEventListener("change", () => {
        const file = input.files?.[0];
        if (file) uploadTrack(role, file);
        input.value = "";
      });
    }

    document.querySelectorAll("[data-drop-role]").forEach((zone) => {
      const role = zone.dataset.dropRole;
      zone.addEventListener("dragover", (event) => {
        event.preventDefault();
        if (state.project) zone.classList.add("is-dragover");
      });
      zone.addEventListener("dragleave", () => zone.classList.remove("is-dragover"));
      zone.addEventListener("drop", (event) => {
        event.preventDefault();
        zone.classList.remove("is-dragover");
        const file = event.dataTransfer?.files?.[0];
        if (file) uploadTrack(role, file);
      });
    });

    for (const canvas of elements.canvases.values()) {
      canvas.addEventListener("pointerdown", beginSelectionDrag);
      canvas.addEventListener("pointermove", updateSelectionDrag);
      canvas.addEventListener("pointerup", finishSelectionDrag);
      canvas.addEventListener("pointercancel", cancelSelectionDrag);
      canvas.addEventListener("lostpointercapture", cancelSelectionDrag);
    }
    window.addEventListener("blur", cancelSelectionDrag);
    elements.alignmentGrip.addEventListener("pointerdown", beginAlignmentDrag);
    elements.alignmentGrip.addEventListener("pointermove", updateAlignmentDrag);
    elements.alignmentGrip.addEventListener("pointerup", finishAlignmentDrag);
    elements.alignmentGrip.addEventListener("pointercancel", cancelAlignmentDrag);
    window.addEventListener("blur", cancelAlignmentDrag);
    elements.alignmentSampleForm.addEventListener("submit", applyAlignmentSamples);
    elements.alignmentSamples.addEventListener("change", applyAlignmentSamples);
    elements.alignmentStart.addEventListener("click", enterAlignmentEditMode);
    elements.alignmentConfirm.addEventListener("click", () => submitAlignment(state.alignmentDraftOffsetSamples));
    elements.alignmentCancel.addEventListener("click", () => leaveAlignmentEditMode());
    elements.alignmentExit.addEventListener("click", () => {
      if (state.alignmentDraftOffsetSamples === committedAlignmentOffset()) leaveAlignmentEditMode();
    });
    elements.alignmentReset.addEventListener("click", () => {
      if (state.alignmentEditMode) setAlignmentDraft(0);
    });

    document.querySelectorAll("[data-monitor-role]").forEach((button) => {
      button.addEventListener("click", () => monitorTrack(button.dataset.monitorRole));
    });

    elements.playButton.addEventListener("click", () => {
      if (state.playing) stopPlayback(true);
      else playFrom(state.playheadSample);
    });
    elements.stopButton.addEventListener("click", () => stopPlayback(true));
    elements.auditionAButton.addEventListener("click", () => switchAudition("A"));
    elements.auditionBButton.addEventListener("click", () => switchAudition("B"));
    elements.contextAButton.addEventListener("click", () => activateContext("a"));
    elements.contextBButton.addEventListener("click", () => activateContext("b"));
    elements.candidateVolumeRange.addEventListener("input", () => changeCandidateVolume(elements.candidateVolumeRange.value));
    elements.candidateVolumeDb.addEventListener("input", () => changeCandidateVolume(elements.candidateVolumeDb.value));
    elements.candidateVolumeDown.addEventListener("click", () => changeCandidateVolume(state.volumeDraft.gainDb - 0.5));
    elements.candidateVolumeUp.addEventListener("click", () => changeCandidateVolume(state.volumeDraft.gainDb + 0.5));
    elements.candidateVolumeReset.addEventListener("click", () => changeCandidateVolume(0));
    elements.candidateVolumeAuto.addEventListener("click", () => previewCandidateVolume(null, false));
    elements.candidateVolumePlay.addEventListener("click", () => previewCandidateVolume(state.volumeDraft.gainDb, true));
    elements.candidateVolumeSave.addEventListener("click", () => matchCandidateVolume(state.activeCandidateId));

    elements.zoomRange.addEventListener("input", changeZoom);
    elements.timelineScroll.addEventListener("input", changeTimelineScroll);
    elements.zoomInButton.addEventListener("click", () => zoomByStep(1.5));
    elements.zoomOutButton.addEventListener("click", () => zoomByStep(1 / 1.5));
    elements.fitSelectionButton.addEventListener("click", fitSelection);
    elements.fitButton.addEventListener("click", fitTimeline);
    for (const canvas of [elements.rulerCanvas, ...elements.canvases.values()]) {
      canvas.addEventListener("wheel", zoomFromWheel, { passive: false });
    }

    elements.clearSelectionButton.addEventListener("click", clearSelection);
    elements.selectAtPlayhead.addEventListener("click", () => {
      if (!state.project || state.alignmentEditMode || state.busyCount || state.selection) return;
      const total = timelineSampleCount();
      const rate = state.project.canonical_sample_rate;
      if (!currentCoverSelectionBinding() || total < 1) return;
      const start = state.playheadSample >= total ? Math.max(0, total - rate) : state.playheadSample;
      elements.semanticStartInput.value = String(start);
      elements.semanticEndInput.value = String(Math.min(start + rate, total));
      applySelectionInputs();
      elements.semanticStartInput.focus();
    });
    elements.semanticStartInput.addEventListener("change", applySelectionInputs);
    elements.semanticEndInput.addEventListener("change", applySelectionInputs);
    elements.renderContextInput.addEventListener("input", handleSpanControlChange);
    elements.blendMarginInput.addEventListener("input", handleSpanControlChange);

    elements.createRepairButton.addEventListener("click", () => createRepair(false));
    elements.createSessionRepairButton.addEventListener("click", () => createRepair(true));
    elements.useCurrentCoverSelectionButton.addEventListener("click", useSelectionForCurrentCover);
    elements.createClipButton.addEventListener("click", createSelectionClip);
    document.querySelectorAll('input[name="repairMethod"]').forEach((input) => {
      input.addEventListener("change", () => { resetVevo2Inputs(); renderVevo2(); });
    });
    elements.vevo2FullRenderButton.addEventListener("click", () => {
      const spans = computedSpans();
      if (!spans) return;
      spans.render_span = { start_sample: 0, end_sample: timelineSampleCount() };
      state.spanOverride = spans;
      state.activeRepairId = null;
      state.activeCandidateId = null;
      state.reviewSelectionId = null;
      state.reviewMode = false;
      renderProject();
    });
    elements.vevo2OffsetInput.addEventListener("input", () => {
      elements.vevo2AlignmentConfirmed.checked = false;
      elements.vevo2TargetConfirmed.checked = false;
      elements.vevo2ExperimentConfirmed.checked = false;
      renderVevo2();
    });
    for (const input of [elements.vevo2AlignmentConfirmed, elements.vevo2TargetConfirmed,
      elements.vevo2ExperimentConfirmed]) input.addEventListener("change", renderVevo2);
    elements.generateVevo2Button.addEventListener("click", generateVevo2Candidate);

    elements.candidateImportZone.addEventListener("click", openCandidatePicker);
    elements.candidateImportZone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openCandidatePicker();
      }
    });
    elements.candidateImportZone.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (state.activeRepairId) elements.candidateImportZone.classList.add("is-dragover");
    });
    elements.candidateImportZone.addEventListener("dragleave", () => {
      elements.candidateImportZone.classList.remove("is-dragover");
    });
    elements.candidateImportZone.addEventListener("drop", (event) => {
      event.preventDefault();
      elements.candidateImportZone.classList.remove("is-dragover");
      const file = event.dataTransfer?.files?.[0];
      if (file) importCandidate(file);
    });
    elements.candidateFileInput.addEventListener("change", () => {
      const file = elements.candidateFileInput.files?.[0];
      if (file) importCandidate(file);
      elements.candidateFileInput.value = "";
    });
    elements.adoptCandidateButton.addEventListener("click", adoptCandidate);
    elements.qualityWorkflowButton.addEventListener("click", () => runQualityWorkflow());
    elements.completeReviewButton.addEventListener("click", completeHumanReview);
    elements.benchmarkButton.addEventListener("click", runBurstNoiseBenchmark);

    elements.undoButton.addEventListener("click", () => moveHistory("undo"));
    elements.redoButton.addEventListener("click", () => moveHistory("redo"));
    elements.fullExportButton.addEventListener("click", exportFull);
    elements.selectionExportButton.addEventListener("click", exportSelection);

    document.addEventListener("keydown", handleKeyboardShortcuts);
  }

  function installResizeObserver() {
    const observer = new ResizeObserver(() => {
      updateViewBounds();
      drawAll();
    });
    observer.observe(elements.timelineViewport);
    observer.observe(elements.candidatePreviewCanvas);
  }

  async function refreshSession() {
    const response = await fetch(`${API}/session`, { cache: "no-store" });
    if (!response.ok) throw new ApiError(t("session tokenを取得できません"), "SESSION_FAILED", response.status);
    const payload = await response.json();
    if (!payload.token) throw new ApiError(t("session tokenが空です"), "SESSION_FAILED", response.status);
    state.token = payload.token;
    state.vevo2Enabled = payload.vevo2_experimental_enabled === true;
    return payload;
  }

  async function request(path, options = {}) {
    const method = (options.method || "GET").toUpperCase();
    const headers = new Headers(options.headers || {});
    let body = options.body;

    if (Object.prototype.hasOwnProperty.call(options, "json")) {
      headers.set("Content-Type", "application/json; charset=utf-8");
      body = JSON.stringify(options.json);
    }
    const isApiRequest = path.startsWith(API);
    if (isApiRequest) {
      if (!state.token) await refreshSession();
      headers.set("X-VR-Token", state.token);
    }

    const response = await fetch(path, {
      method,
      headers,
      body,
      cache: "no-store",
    });

    if (!response.ok) {
      let payload = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      const errorBody = payload?.error || {};
      if (response.status === 403 && errorBody.code === "INVALID_SESSION_TOKEN" && !options.retried) {
        await refreshSession();
        return request(path, { ...options, retried: true });
      }
      throw new ApiError(
        window.VRApiError(errorBody.code, errorBody.message || `${response.status} ${response.statusText}`),
        errorBody.code || "HTTP_ERROR",
        response.status,
        errorBody.details || {}
      );
    }

    if (options.responseType === "blob") return response.blob();
    if (options.responseType === "volume-preview") {
      const header = response.headers.get("X-VR-Gain-Db");
      const gainDb = Number(header);
      if (header === null || !Number.isFinite(gainDb) || gainDb < -24 || gainDb > 24) {
        throw new ApiError(t("音量試聴の応答が不正です"), "INVALID_VOLUME_PREVIEW");
      }
      return {blob: await response.blob(), gainDb};
    }
    if (response.status === 204) return null;
    const type = response.headers.get("Content-Type") || "";
    return type.includes("application/json") ? response.json() : response;
  }

  async function loadProjectList(preferredId = null) {
    const payload = await request(`${API}/projects`);
    state.projects = Array.isArray(payload) ? payload : payload.projects || [];
    renderProjectOptions();

    const storedId = preferredId || localStorage.getItem(PROJECT_STORAGE_KEY);
    const selected = state.projects.find((project) => project.project_id === storedId) || state.projects[0];
    if (selected) {
      elements.projectSelect.value = selected.project_id;
      await loadProject(selected.project_id);
    } else {
      renderEmptyProject();
      setStatus(t("新規プロジェクトを作成してください。"), "idle");
    }
  }

  function renderProjectOptions() {
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = state.projects.length ? t("プロジェクトを選択") : t("プロジェクトはありません");
    elements.projectSelect.replaceChildren(placeholder);
    for (const project of state.projects) {
      const option = document.createElement("option");
      option.value = project.project_id;
      option.textContent = `${project.name} · ${formatRate(project.canonical_sample_rate)}`;
      elements.projectSelect.append(option);
    }
  }

  async function loadProject(projectId) {
    leaveAlignmentEditMode(false);
    setBusy(true);
    setStatus(t("プロジェクトを読み込んでいます…"), "busy");
    try {
      const project = await request(`${API}/projects/${encodeURIComponent(projectId)}`);
      state.waveforms.clear();
      state.candidateWaveforms.clear();
      state.activeRepairId = null;
      state.activeCandidateId = null;
      state.reviewSelectionId = null;
      state.reviewMode = false;
      state.selection = null;
      state.selectionSourceRole = null;
      state.selectionBinding = null;
      state.spanOverride = null;
      state.view.zoom = 1;
      state.view.startSample = 0;
      state.playheadSample = 0;
      applyProject(project);
      await loadProjectWaveforms();
      setStatus(t("プロジェクトを読み込みました。"), "success");
    } catch (error) {
      handleError(error, t("プロジェクトを読み込めません"));
    } finally {
      setBusy(false);
    }
  }

  function applyProject(project, options = {}) {
    if (!project || !project.project_id) throw new ApiError(t("project responseが不正です"), "INVALID_PROJECT");
    cancelAlignmentDrag();
    if (!options.preserveAlignmentEdit) leaveAlignmentEditMode(false);
    if (state.contextAudio && !contextBindingMatchesProject(state.contextAudio, project)) clearContextAudio();
    if (state.volumeDraft && !contextBindingMatchesProject(state.volumeDraft, project)) resetCandidateVolume();
    const previousCoverId = state.project?.tracks?.current_cover?.canonical_artifact_id;
    const nextCoverId = project.tracks?.current_cover?.canonical_artifact_id;
    if (state.project?.project_id !== project.project_id || previousCoverId !== nextCoverId
        || state.project?.artifacts?.[previousCoverId]?.blob_sha256
           !== project.artifacts?.[nextCoverId]?.blob_sha256) {
      state.waveforms.delete("current_cover");
      ++state.waveformGeneration;
    }
    if (state.project?.project_id !== project.project_id) {
      state.selection = null;
      state.selectionSourceRole = null;
      state.selectionBinding = null;
      state.spanOverride = null;
    } else if (state.selectionBinding && !selectionBindingMatchesProject(state.selectionBinding, project)) {
      state.selection = null;
      state.selectionSourceRole = null;
      state.selectionBinding = null;
      state.spanOverride = null;
    }
    state.project = project;
    state.timebaseReadiness = null;
    const readinessGeneration = ++state.readinessGeneration;
    localStorage.setItem(PROJECT_STORAGE_KEY, project.project_id);
    elements.projectSelect.value = project.project_id;

    const repairIds = new Set((project.repairs || []).map((repair) => repair.repair_id));
    if (state.activeRepairId && !repairIds.has(state.activeRepairId)) {
      state.activeRepairId = null;
      state.activeCandidateId = null;
      state.reviewSelectionId = null;
      state.reviewMode = false;
      state.spanOverride = null;
    }
    const candidateIds = new Set((project.candidates || []).map((candidate) => candidate.candidate_id));
    if (state.activeCandidateId && !candidateIds.has(state.activeCandidateId)) {
      state.activeCandidateId = null;
    }
    if (state.reviewSelectionId && !candidateIds.has(state.reviewSelectionId)) {
      state.reviewSelectionId = null;
      state.reviewMode = false;
    }

    const timelineEnd = project.timeline?.end_sample || 0;
    if (state.selection && state.selection.end_sample > timelineEnd) clearSelection(false);
    state.playheadSample = clamp(state.playheadSample, 0, timelineEnd);
    updateViewBounds();
    renderProject();
    if (options.reloadWaveforms) loadProjectWaveforms();
    loadTimebaseReadiness(project, readinessGeneration);
  }

  async function loadTimebaseReadiness(project, generation) {
    try {
      const readiness = await request(`${API}/projects/${encodeURIComponent(project.project_id)}/timebase-readiness`);
      if (generation !== state.readinessGeneration || state.project?.project_id !== project.project_id) return;
      if (readiness.document_revision !== state.project.document_revision
          || readiness.head_revision_id !== state.project.history_state?.head_revision_id) return;
      state.timebaseReadiness = readiness;
    } catch (error) {
      if (generation !== state.readinessGeneration) return;
      state.timebaseReadiness = null;
    }
    renderTimebaseReadiness();
    updateControls();
  }

  function renderEmptyProject() {
    leaveAlignmentEditMode(false);
    clearContextAudio();
    state.project = null;
    state.timebaseReadiness = null;
    ++state.readinessGeneration;
    state.waveforms.clear();
    elements.projectTitle.textContent = t("未選択");
    elements.sampleRateValue.textContent = "—";
    elements.projectLengthValue.textContent = "—";
    elements.revisionValue.textContent = "—";
    renderProject();
    drawAll();
  }

  function renderProject() {
    const project = state.project;
    if (project) {
      elements.projectTitle.textContent = project.name;
      elements.sampleRateValue.textContent = formatRate(project.canonical_sample_rate);
      elements.projectLengthValue.textContent = formatDurationSamples(project.timeline?.end_sample || 0);
      elements.revisionValue.textContent = `r${project.document_revision ?? 0}`;
    }
    renderTrackStates();
    renderAlignment();
    renderTimebaseReadiness();
    renderRepairs();
    renderCandidates();
    renderQualityState();
    renderSelection();
    updateControls();
    updateTimeReadout();
    drawAll();
  }

  function renderTimebaseReadiness() {
    const readiness = state.timebaseReadiness;
    const container = elements.fullTrackReadiness;
    if (!state.project) {
      container.textContent = t("Full-track Repair Session: Project未選択");
      container.className = "session-readiness";
      return;
    }
    const shapeText = (label, shape) => shape
      ? `${label}: loaded · ${shape.sample_count.toLocaleString("ja-JP")} samples · ${formatRate(shape.sample_rate)} · ${shape.channels}ch · PCM${shape.sample_width_bytes * 8}`
      : `${label}: missing`;
    const canonicalShape = (role) => {
      const artifactId = state.project.tracks?.[role]?.canonical_artifact_id;
      return artifactId ? state.project.artifacts?.[artifactId]?.audio || null : null;
    };
    const original = readiness ? readiness.original_vocal : canonicalShape("original_vocal");
    const converted = readiness ? readiness.current_cover : canonicalShape("current_cover");
    const reasonLabel = {
      missing_original: t("Original Vocal未読込"),
      missing_current_cover: t("Current Cover未読込"),
      invalid_canonical_shape: t("canonical形式が不正"),
      canonical_shape_mismatch: t("canonical仕様が不一致"),
    };
    const result = readiness
      ? readiness.timebase_compatible ? t("YES（同じcanonical sample grid。音響同期は未検証）")
        : t(`NO（${reasonLabel[readiness.reason] || "不一致"}${readiness.mismatch_fields?.length ? `: ${readiness.mismatch_fields.join(", ")}` : ""}。自動補正なし）`)
      : t("確認中／取得不可（Session操作不可）");
    const lengthNote = readiness?.timebase_compatible && original?.sample_count !== converted?.sample_count
      ? t(" | 全体長は異なります。修復に使うGuide範囲は作成時に確認します。") : "";
    container.textContent = `${shapeText("Original Vocal", original)} | ${shapeText("Current Cover", converted)} | Timebase compatible: ${result}${lengthNote}`;
    container.className = `session-readiness${readiness ? readiness.timebase_compatible ? " is-ready" : " is-incompatible" : ""}`;
  }

  function renderTrackStates() {
    for (const { role } of TRACKS) {
      const track = state.project?.tracks?.[role] || null;
      const card = document.querySelector(`[data-upload-role="${role}"]`);
      const status = document.querySelector(`[data-asset-status="${role}"]`);
      const empty = document.querySelector(`[data-empty-role="${role}"]`);
      if (!card || !status || !empty) continue;
      card.dataset.loaded = track ? "true" : "false";
      empty.hidden = Boolean(track);
      if (!track) {
        status.textContent = role === "reference_voice" ? t("任意・ファイルを選択") : t("ファイルを選択");
        continue;
      }
      const source = state.project.artifacts?.[track.source_artifact_id];
      const canonical = state.project.artifacts?.[track.canonical_artifact_id];
      const filename = source?.original_filename || "audio.wav";
      const sampleCount = canonical?.audio?.sample_count;
      status.textContent = sampleCount
        ? `${filename} · ${formatCompactDuration(sampleCount, state.project.canonical_sample_rate)}`
        : filename;
    }
  }

  function canCancelDraftRepair(repair) {
    const project = state.project;
    const coverId = project?.tracks?.current_cover?.canonical_artifact_id;
    return Boolean(project && repair.status === "draft" && coverId
      && repair.base_current_cover_artifact_id === coverId
      && !(project.candidates || []).some((item) => item.repair_id === repair.repair_id)
      && !(project.adoptions || []).some((item) => item.repair_id === repair.repair_id)
      && !(project.guide_artifacts || []).some((item) => item.target_repair_id === repair.repair_id));
  }

  function renderRepairs() {
    const repairs = state.project?.repairs || [];
    const numbers = activeRepairNumbers();
    elements.repairCountBadge.textContent = String(repairs.length);
    if (!repairs.length) {
      const paragraph = document.createElement("p");
      paragraph.append(t("波形をドラッグして"), document.createElement("br"), t("最初の修復範囲を作成します。"));
      elements.repairList.className = "repair-list empty-state-small";
      elements.repairList.replaceChildren(paragraph);
      return;
    }

    elements.repairList.className = "repair-list";
    const fragment = document.createDocumentFragment();
    repairs.forEach((repair, index) => {
      const row = document.createElement("div");
      row.className = "repair-row";
      const button = document.createElement("button");
      button.type = "button";
      button.className = `repair-item${repair.repair_id === state.activeRepairId ? " is-active" : ""}`;
      const copy = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = `${numbers.has(repair.repair_id) ? `#${numbers.get(repair.repair_id)}` : "—"} ${repair.label || t(`修復 ${index + 1}`)}`;
      const meta = document.createElement("small");
      const semantic = repair.spans?.semantic_span;
      const candidateCount = (state.project.candidates || []).filter((item) => item.repair_id === repair.repair_id).length;
      const hasLocalVevo2Candidate = (state.project.candidates || []).some((item) =>
        item.repair_id === repair.repair_id && item.producer?.kind === "adapter_generated"
          && item.producer?.input_scope === "repair_render");
      const adopted = (state.project.adoptions || []).some((item) => item.repair_id === repair.repair_id);
      meta.textContent = `${semantic ? formatSpan(semantic) : t("spanなし")} · ${repair.status} · Candidate ${candidateCount} · ${adopted ? t("採用済み") : t("未採用")}`;
      copy.append(title, meta);
      const arrow = document.createElement("i");
      arrow.textContent = "›";
      button.append(copy, arrow);
      button.addEventListener("click", () => selectRepair(repair.repair_id));
      row.append(button);
      const render = repair.spans?.render_span;
      const guide = state.project.artifacts?.[repair.guide_source?.resolved_audio_artifact_id];
      const base = state.project.artifacts?.[repair.base_current_cover_artifact_id];
      const knots = repair.guide_source?.source_time_map?.knots;
      const guideOffset = knots?.[0]?.artifact_sample - knots?.[0]?.project_sample;
      const guideRenderAvailable = render && knots?.length === 2
        && knots.every((knot) => Number.isInteger(knot.artifact_sample) && Number.isInteger(knot.project_sample))
        && guideOffset === knots[1].artifact_sample - knots[1].project_sample
        && knots[0].project_sample <= render.start_sample && knots[1].project_sample >= render.end_sample
        && render.start_sample + guideOffset >= 0
        && render.end_sample + guideOffset <= guide?.audio?.sample_count;
      if (state.vevo2Enabled && !state.vevo2Busy && repair.status !== "stale_base"
          && repair.strategy === "voice_conversion"
          && guide?.blob_sha256 === repair.guide_source?.source_artifact_sha256
          && base?.blob_sha256 === repair.base_current_cover_sha256
          && guideRenderAvailable
          && base?.audio?.sample_count === timelineSampleCount()
          && repair.base_current_cover_artifact_id === state.project.tracks?.current_cover?.canonical_artifact_id
          && render && render.end_sample <= timelineSampleCount()
          && render.end_sample - render.start_sample <= 30 * state.project.canonical_sample_rate) {
        const generate = document.createElement("button");
        generate.type = "button";
        generate.className = "repair-generate";
        generate.textContent = hasLocalVevo2Candidate ? "Retry / Generate Another" : "Generate Candidate";
        generate.setAttribute("aria-label", t(`${repair.label || "選択区間"}の局所Candidateを1回生成`));
        generate.addEventListener("click", () => generateLocalVevo2Candidate(repair.repair_id));
        row.append(generate);
      }
      if (canCancelDraftRepair(repair)) {
        const cancel = document.createElement("button");
        cancel.type = "button";
        cancel.className = "repair-cancel";
        cancel.textContent = t("取消");
        cancel.setAttribute("aria-label", t(`${repair.label || "選択区間"}を取り消す`));
        cancel.addEventListener("click", () => cancelDraftRepair(repair.repair_id));
        row.append(cancel);
      }
      fragment.append(row);
    });
    elements.repairList.replaceChildren(fragment);
  }

  function activeRepairNumbers() {
    const numbers = new Map();
    for (const repair of state.project?.repairs || []) {
      if (repair.status !== "stale_base") numbers.set(repair.repair_id, numbers.size + 1);
    }
    return numbers;
  }

  function candidateAdoptionConflictReason(candidateId) {
    // Advisory UI only. The server remains authoritative, including race checks.
    const overlap = candidateMarginOverlap(candidateId);
    if (!overlap.conflicts.length || overlap.resolvable) return "";
    return t(`採用済みの「${overlap.labels.join("」「")}」と修復対象が重なるか、範囲を確認できません。`)
      + t("候補だけ聴くことはできますが、Context B・音量調整・同時採用はできません。再生成では解消しません。");
  }

  function candidateMarginOverlap(candidateId) {
    const project = state.project;
    const candidate = (project?.candidates || []).find((item) => item.candidate_id === candidateId);
    const empty = { conflicts: [], labels: [], resolvable: false };
    if (!candidate) return empty;
    const region = (project.composite_repair_regions || []).find(
      (item) => item.repair_ids.includes(candidate.repair_id));
    if (!region) return empty;
    const conflicts = (project.adoptions || []).filter((item) => item.repair_id !== candidate.repair_id
      && region.repair_ids.includes(item.repair_id));
    if (!conflicts.length) return empty;
    const labels = conflicts.map((item) => (project.repairs || []).find(
      (repair) => repair.repair_id === item.repair_id)?.label || t("別の修復箇所"));
    const semantic = (id) => (project.repairs || []).find((r) => r.repair_id === id)?.spans?.semantic_span;
    const valid = (s) => s && Number.isSafeInteger(s.start_sample) && Number.isSafeInteger(s.end_sample)
      && s.start_sample >= 0 && s.start_sample < s.end_sample;
    const selected = semantic(candidate.repair_id);
    const resolvable = valid(selected) && conflicts.every((item) => {
      const other = semantic(item.repair_id);
      return valid(other) && (selected.end_sample <= other.start_sample || other.end_sample <= selected.start_sample);
    });
    return { conflicts, labels, resolvable };
  }

  function candidateMarginOverlapNotice(candidateId) {
    const overlap = candidateMarginOverlap(candidateId);
    return overlap.resolvable
      ? t("近くに採用済みの修復があります。Bは両方を含む完成形です。つなぎ余白は混合されます。聴いてからAdoptしてください。")
      : candidateAdoptionConflictReason(candidateId);
  }

  function renderCandidates() {
    const candidates = activeRepairCandidates();
    const groups = candidateVolumeGroups(candidates);
    elements.candidateCountBadge.textContent = String(groups.length);
    if (!candidates.length) {
      const paragraph = document.createElement("p");
      paragraph.textContent = state.activeRepairId
        ? t("Candidateはまだありません。")
        : t("修復リージョンを選択してください。");
      elements.candidateList.className = "candidate-list empty-state-small";
      elements.candidateList.replaceChildren(paragraph);
    } else {
      elements.candidateList.className = "candidate-list";
      const fragment = document.createDocumentFragment();
      const renderRow = (candidate, index) => {
        const adopted = isCandidateAdopted(candidate.candidate_id);
        const rejected = isCandidateRejected(candidate.candidate_id);
        const info = candidateDisplayInfo(candidate, index);
        const eligible = candidateSelectionEligible(candidate.candidate_id);
        const selectedByDecision = latestDecision()?.selected_candidate_id === candidate.candidate_id;
        const button = document.createElement("button");
        button.type = "button";
        button.disabled = false;
        button.setAttribute("aria-disabled", "false");
        button.className = [
          "candidate-item",
          candidate.candidate_id === state.activeCandidateId ? "is-active" : "",
          adopted ? "is-adopted" : "",
          rejected ? "is-rejected" : "",
          info.isNoOp ? "is-no-op" : "",
          selectedByDecision ? "is-decision" : "",
        ].filter(Boolean).join(" ");
        const number = document.createElement("span");
        number.className = "candidate-number";
        number.textContent = info.isNoOp ? "Ø" : String(index + 1).padStart(2, "0");
        const copy = document.createElement("span");
        const title = document.createElement("strong");
        title.textContent = info.title;
        const badges = document.createElement("span");
        badges.className = "candidate-badges";
        for (const badge of info.badges) badges.append(makeQualityBadge(badge.label, badge.tone));
        const meta = document.createElement("small");
        meta.textContent = info.method;
        copy.append(title, badges, meta);
        const marker = document.createElement("span");
        marker.className = "candidate-state";
        marker.textContent = adopted ? "✓" : rejected ? "×" : selectedByDecision ? t("決") : eligible ? "›" : "×";
        button.append(number, copy, marker);
        button.addEventListener("click", () => selectCandidate(candidate.candidate_id));
        const row = document.createElement("div");
        row.className = "candidate-row";
        const actions = document.createElement("div");
        actions.className = "candidate-actions";
        const addAction = (label, disabled, handler) => {
          const action = document.createElement("button");
          action.type = "button";
          action.textContent = label;
          action.disabled = disabled;
          action.setAttribute("aria-label", `${info.title}: ${label}`);
          action.addEventListener("click", handler);
          actions.append(action);
          return action;
        };
        const conflictReason = candidateAdoptionConflictReason(candidate.candidate_id);
        const contextBBlocked = rejected || adopted || state.contextBusy || Boolean(conflictReason)
          || (state.project.adoptions || []).some((item) => item.repair_id === candidate.repair_id)
          || activeCandidateQualitySummaries().length > 0;
        addAction(t("候補だけ聴く"), false, async () => {
          await selectCandidate(candidate.candidate_id);
          await playFrom(candidate.render_span.start_sample);
        });
        addAction("Context A", state.contextBusy, async () => {
          await selectCandidate(candidate.candidate_id);
          await activateContext("a");
        });
        const contextBAction = addAction("Context B", contextBBlocked, async () => {
          await selectCandidate(candidate.candidate_id);
          await activateContext("b");
        });
        contextBAction.title = conflictReason;
        if (!info.isNoOp) {
          const volumeAction = addAction(t("音量を調整"), contextBBlocked || state.busyCount > 0,
            async () => { await selectCandidate(candidate.candidate_id); elements.candidateVolumePanel.scrollIntoView({block: "nearest"}); });
          volumeAction.classList.add("volume-match-button");
          volumeAction.title = t("スライダーやdB入力で調整し、Bで聴いてから保存できます。調整前は残します。");
        }
        const adoptAction = addAction("Adopt", adopted || !eligible || Boolean(conflictReason) || activeCandidateQualitySummaries().length > 0
          || (state.volumeDraft?.candidateId === candidate.candidate_id && (state.volumeDraft.gainDb !== 0 || state.volumeBusy)),
          async () => { await selectCandidate(candidate.candidate_id); await adoptCandidate(); });
        adoptAction.title = conflictReason;
        addAction("Reject", adopted || rejected, () => rejectCandidate(candidate.candidate_id));
        row.append(button, actions);
        return row;
      };
      groups.forEach(({ current, history }) => {
        fragment.append(renderRow(current.candidate, current.index));
        if (!history.length) return;
        const details = document.createElement("details");
        details.className = "candidate-volume-history";
        details.open = history.some(({ candidate }) => candidate.candidate_id === state.activeCandidateId);
        const summary = document.createElement("summary");
        summary.textContent = t(`調整前・別の音量 (${history.length})`);
        const help = document.createElement("p");
        help.textContent = t("調整前の音声は残しています。選ぶと比較できます。採用はAdoptで明示的に行います。");
        details.append(summary, help);
        history.forEach(({ candidate, index }) => details.append(renderRow(candidate, index)));
        fragment.append(details);
      });
      elements.candidateList.replaceChildren(fragment);
    }

    const candidate = activeCandidate();
    if (candidate) {
      const index = candidates.findIndex((item) => item.candidate_id === candidate.candidate_id);
      const info = candidateDisplayInfo(candidate, Math.max(0, index));
      elements.activeCandidateName.textContent = info.title;
      const statusParts = info.badges.map((badge) => badge.label);
      if (isCandidateAdopted(candidate.candidate_id)) statusParts.unshift(t("採用済み"));
      elements.candidateStatusLabel.textContent = statusParts.length
        ? statusParts.join(" · ")
        : info.method;
    } else {
      elements.activeCandidateName.textContent = t("Candidate未選択");
      elements.candidateStatusLabel.textContent = state.activeRepairId ? t("Candidate選択待ち") : t("Repair未選択");
      drawCandidatePreview();
    }
    if (elements.contextAvailability) {
      elements.contextAvailability.textContent = candidate ? candidateMarginOverlapNotice(candidate.candidate_id) : "";
      elements.contextAvailability.hidden = !elements.contextAvailability.textContent;
    }
    if (elements.candidateVolumePanel) renderCandidateVolume();
  }

  function candidateVolumeGroups(candidates) {
    // Presentation only: never remove Candidates, change decisions or adopt a version.
    // Only an earlier source in the same Repair can establish a volume lineage.
    const byId = new Map(), groups = [];
    candidates.forEach((candidate, index) => {
      const sourceId = candidate.producer?.volume_match?.source_candidate_id;
      const source = byId.get(sourceId);
      let group = source && source.candidate.repair_id === candidate.repair_id ? source.group : null;
      if (!group || state.reviewMode) {
        group = [];
        groups.push(group);
      }
      const item = { candidate, index, group };
      group.push(item);
      byId.set(candidate.candidate_id, item);
    });
    return groups.map((versions) => {
      const current = versions.find(({ candidate }) => isCandidateAdopted(candidate.candidate_id))
        || [...versions].reverse().find(({ candidate }) => !isCandidateRejected(candidate.candidate_id))
        || versions[versions.length - 1];
      return { current, history: versions.filter((item) => item !== current) };
    });
  }

  function renderQualityState() {
    const scoped = activeQualityState();
    const ranking = latestRanking();
    const review = latestReview();
    const summaries = activeCandidateQualitySummaries();
    const hasWorkflow = Boolean(scoped && (summaries.length || ranking || review));

    const hasHardFailure = summaries.some(
      (item) => String(item.quality_status || "").toUpperCase() === "HARD_REJECTED"
    );
    const hasIncompleteEvidence = summaries.some(
      (item) => String(item.quality_status || "").toUpperCase() === "EVIDENCE_INCOMPLETE"
    );
    const overallTone = hasHardFailure
      ? "fail"
      : hasIncompleteEvidence
        ? "incomplete"
        : hasWorkflow
          ? "pass"
          : "neutral";
    elements.qualityStateBadge.textContent = !state.activeRepairId
      ? t("Repair未選択")
      : hasHardFailure
        ? "Hard failure"
        : hasIncompleteEvidence
          ? t("証拠未完了")
          : hasWorkflow
            ? t("評価済み")
            : t("未評価");
    elements.qualityStateBadge.className = `quality-badge is-${overallTone}`;

    if (ranking) {
      const entries = rankingCandidates(ranking);
      const eligible = entries.filter((entry) => entry.ranking_eligible !== false).length;
      const experimental = String(ranking.weight_profile_status || ranking.status || "").toUpperCase() === "EXPERIMENTAL";
      elements.rankingStatusLabel.textContent = t(`${experimental ? "実験" : "内部"}順位 · ${eligible}/${entries.length} eligible`);
    } else {
      elements.rankingStatusLabel.textContent = summaries.length ? t("順位待ち") : t("未作成");
    }

    const inventory = evaluatorInventory();
    if (inventory.length) {
      const available = inventory.filter((item) => evaluatorStatus(item) === "AVAILABLE").length;
      const experimental = inventory.filter((item) => evaluatorStatus(item) === "EXPERIMENTAL").length;
      const blocked = inventory.filter((item) => evaluatorStatus(item) === "BLOCKED").length;
      const uncalibrated = inventory.filter(
        (item) => evaluatorStatus(item) === "UNCALIBRATED"
          || String(item?.calibration_status || "").toUpperCase() === "UNCALIBRATED"
      ).length;
      const unavailable = inventory.filter((item) => evaluatorStatus(item) === "UNAVAILABLE").length;
      elements.evaluatorStatusLabel.textContent = [
        t(`利用可能 ${available}`),
        experimental ? t(`実験 ${experimental}`) : null,
        uncalibrated ? t(`未較正 ${uncalibrated}`) : null,
        blocked ? `Blocked ${blocked}` : null,
        unavailable ? t(`未接続 ${unavailable}`) : null,
      ].filter(Boolean).join(" · ");
    } else {
      elements.evaluatorStatusLabel.textContent = t("状態なし");
    }

    const activeSummary = state.activeCandidateId
      ? summaries.find((item) => item.candidate_id === state.activeCandidateId)
      : null;
    const evidence = Array.isArray(activeSummary?.evaluator_evidence)
      ? activeSummary.evaluator_evidence
      : [];
    if (evidence.length) {
      const measured = evidence.filter((item) => String(item.status).toUpperCase() === "MEASURED").length;
      const notEvaluated = evidence.filter((item) => String(item.status).toUpperCase() === "NOT_EVALUATED").length;
      const evidenceUncalibrated = evidence.filter(
        (item) => String(item.calibration_status).toUpperCase() === "UNCALIBRATED"
      ).length;
      elements.evaluatorEvidenceLabel.textContent = [
        `MEASURED ${measured}`,
        `NOT_EVALUATED ${notEvaluated}`,
        `UNCALIBRATED ${evidenceUncalibrated}`,
      ].join(" · ");
    } else {
      elements.evaluatorEvidenceLabel.textContent = hasWorkflow ? t("NO_OP / 評価対象外") : "NOT_EVALUATED";
    }

    renderHumanReview(review);
    renderBenchmarkState();
    renderAuditionLabels();
  }

  function renderHumanReview(review) {
    const visible = Boolean(review && state.activeRepairId);
    elements.humanReviewPanel.hidden = !visible;
    if (!visible) {
      elements.blindReviewList.replaceChildren();
      state.reviewSelectionId = null;
      state.reviewMode = false;
      return;
    }

    const status = String(review.status || "PENDING").toUpperCase();
    const completed = status === "COMPLETED";
    const order = reviewCandidateOrder(review);
    const storedSelection = review.selected_candidate_id || null;
    if (storedSelection) state.reviewSelectionId = storedSelection;
    if (state.reviewSelectionId && !order.includes(state.reviewSelectionId)) state.reviewSelectionId = null;

    elements.humanReviewStatusBadge.textContent = completed ? t("完了") : t("未完了");
    elements.humanReviewStatusBadge.className = `quality-badge ${completed ? "is-pass" : "is-incomplete"}`;
    elements.humanReviewQuestion.textContent = review.question && t(review.question)
      || t("どちらが元の歌唱を保ったまま、発音を正しく修正できていますか？");

    const fragment = document.createDocumentFragment();
    order.forEach((candidateId, index) => {
      const candidate = candidateById(candidateId);
      if (!candidate) return;
      const eligible = candidateSelectionEligible(candidateId);
      const selected = state.reviewSelectionId === candidateId;
      const option = document.createElement("button");
      option.type = "button";
      option.className = `blind-review-option${selected ? " is-selected" : ""}`;
      option.disabled = completed;
      option.setAttribute("role", "radio");
      option.setAttribute("aria-checked", String(selected));
      option.setAttribute("aria-label", `Blind Candidate ${blindLabel(index)}`);
      const label = document.createElement("span");
      label.textContent = blindLabel(index);
      const copy = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = `Candidate ${blindLabel(index)}`;
      const hint = document.createElement("small");
      hint.textContent = eligible ? t("試聴して選択") : t("選択対象外");
      copy.append(title, hint);
      const marker = document.createElement("i");
      marker.textContent = selected ? "✓" : "○";
      option.append(label, copy, marker);
      option.addEventListener("click", () => selectReviewCandidate(candidateId, index, eligible));
      fragment.append(option);
    });
    elements.blindReviewList.replaceChildren(fragment);
  }

  function renderBenchmarkState() {
    const runs = benchmarkRuns();
    const latest = runs.at(-1) || null;
    if (!latest) {
      elements.benchmarkStatusLabel.textContent = t("未実行");
      return;
    }
    const status = String(latest.status || latest.result_status || "RECORDED").toUpperCase();
    const label = status === "PASS" || status === "COMPLETED" ? "PASS" : status === "FAIL" ? "FAIL" : t("記録済み");
    elements.benchmarkStatusLabel.textContent = `BURST_NOISE · ${label}`;
  }

  function renderSelection() {
    const spans = computedSpans();
    const hasSelection = Boolean(spans);
    if (elements.selectionSourceLabel) {
      elements.selectionSourceLabel.textContent = !hasSelection ? "" : state.activeRepairId
        ? t("保存済みの修復を表示中") : state.selectionSourceRole === "current_cover"
          ? t("修復対象：変換後ボーカル") : state.selectionSourceRole === "original_vocal"
            ? t("選択元：元ボーカル（Guide素材）") : t("修復対象の確認が必要です");
    }
    if (hasSelection) {
      const semantic = spans.semantic_span;
      elements.semanticStartInput.value = String(semantic.start_sample);
      elements.semanticEndInput.value = String(semantic.end_sample);
      elements.selectionDuration.textContent = formatDurationSamples(semantic.end_sample - semantic.start_sample);
      elements.selectionSamples.textContent = formatSpan(semantic);
      elements.semanticSpanValue.textContent = formatSpan(semantic);
      elements.blendSpanValue.textContent = formatSpan(spans.blend_span);
      elements.renderSpanValue.textContent = formatSpan(spans.render_span);
      elements.inspectorStateBadge.textContent = state.activeRepairId ? t("Repair選択中") : t("新規選択");
      elements.inspectorStateBadge.className = "mini-badge";
    } else {
      elements.semanticStartInput.value = "";
      elements.semanticEndInput.value = "";
      elements.selectionDuration.textContent = t("範囲をドラッグして選択");
      elements.selectionSamples.textContent = "[—, —)";
      elements.semanticSpanValue.textContent = "[—, —)";
      elements.blendSpanValue.textContent = "[—, —)";
      elements.renderSpanValue.textContent = "[—, —)";
      elements.inspectorStateBadge.textContent = t("範囲未選択");
      elements.inspectorStateBadge.className = "mini-badge muted";
    }
  }

  function updateControls() {
    const project = state.project;
    const hasProject = Boolean(project);
    const hasCurrent = Boolean(project?.tracks?.current_cover);
    const hasTimeline = timelineSampleCount() > 0;
    const hasSelection = Boolean(state.selection);
    const history = project?.history_state || {};
    const candidate = activeCandidate();

    elements.projectSelect.disabled = !state.token;
    elements.undoButton.disabled = state.alignmentEditMode || (!hasTransientRepairSelection() && !history.can_undo);
    elements.redoButton.disabled = state.alignmentEditMode || !history.can_redo;
    elements.fullExportButton.disabled = !hasCurrent;
    elements.playButton.disabled = !playableSource();
    elements.stopButton.disabled = !state.playing;
    elements.auditionAButton.disabled = !hasCurrent;
    elements.auditionBButton.disabled = !candidate;
    const contextConflictReason = candidate ? candidateAdoptionConflictReason(candidate.candidate_id) : "";
    const contextBBlocked = !candidate || Boolean(contextConflictReason) || isCandidateRejected(candidate.candidate_id)
      || isCandidateAdopted(candidate.candidate_id)
      || (project?.adoptions || []).some((item) => item.repair_id === candidate?.repair_id)
      || activeCandidateQualitySummaries().length > 0;
    elements.contextAButton.disabled = state.contextBusy || !candidate;
    elements.contextBButton.disabled = state.contextBusy || contextBBlocked;
    elements.contextBButton.title = contextConflictReason;
    elements.zoomRange.disabled = !hasTimeline;
    elements.zoomInButton.disabled = !hasTimeline || state.view.zoom >= maximumTimelineZoom() - 1e-9;
    elements.zoomOutButton.disabled = !hasTimeline || state.view.zoom <= 1 + 1e-9;
    elements.fitSelectionButton.disabled = !hasTimeline || !hasSelection || state.alignmentEditMode;
    elements.fitButton.disabled = !hasTimeline;
    elements.timelineScroll.disabled = !hasTimeline || state.view.endSample - state.view.startSample >= timelineSampleCount();

    for (const control of [
      elements.semanticStartInput, elements.semanticEndInput, elements.renderContextInput,
      elements.blendMarginInput, elements.repairLabelInput, elements.issueTypeSelect,
      elements.targetTextInput,
    ]) control.disabled = !hasSelection;

    if (elements.selectAtPlayhead) {
      elements.selectAtPlayhead.hidden = hasSelection;
      elements.selectAtPlayhead.disabled = !hasCurrent || state.alignmentEditMode || state.busyCount > 0;
    }
    elements.clearSelectionButton.disabled = !hasSelection;
    elements.createRepairButton.disabled = state.alignmentEditMode || !hasSelection || !hasCurrent;
    elements.createSessionRepairButton.disabled = state.alignmentEditMode || !hasSelection || !hasCurrent
      || state.selectionSourceRole !== "current_cover"
      || !selectionBindingMatchesProject(state.selectionBinding, state.project)
      || Boolean(state.activeRepairId) || !state.timebaseReadiness?.timebase_compatible;
    const sessionRepairReason = sessionRepairUnavailableReason();
    elements.createSessionRepairButton.title = sessionRepairReason;
    elements.sessionRepairAvailability.textContent = sessionRepairReason || t("この選択範囲をRepairとして追加できます。");
    elements.sessionRepairAvailability.classList.toggle("is-blocked", sessionRepairNeedsWarning());
    if (elements.useCurrentCoverSelectionButton) {
      elements.useCurrentCoverSelectionButton.hidden = !canUseSelectionForCurrentCover();
      elements.useCurrentCoverSelectionButton.disabled = state.busyCount > 0;
    }
    elements.createClipButton.disabled = state.alignmentEditMode || !hasSelection || !hasCurrent;
    elements.selectionExportButton.disabled = !hasExportableRepairRegion();
    const qualityStarted = activeCandidateQualitySummaries().length > 0;
    elements.adoptCandidateButton.disabled = !candidate
      || isCandidateAdopted(candidate.candidate_id)
      || qualityStarted
      || Boolean(contextConflictReason)
      || (state.volumeDraft?.candidateId === candidate?.candidate_id && (state.volumeDraft.gainDb !== 0 || state.volumeBusy))
      || !candidateSelectionEligible(candidate.candidate_id);
    elements.qualityWorkflowButton.disabled = !state.activeRepairId || !activeRepairCandidates().length;
    const review = latestReview();
    elements.completeReviewButton.disabled = !review
      || String(review.status || "").toUpperCase() === "COMPLETED"
      || !state.reviewSelectionId
      || !candidateSelectionEligible(state.reviewSelectionId);
    elements.benchmarkButton.disabled = !hasProject;

    const canImportCandidate = Boolean(state.activeRepairId);
    elements.candidateImportZone.classList.toggle("is-disabled", !canImportCandidate);
    elements.candidateImportZone.tabIndex = canImportCandidate ? 0 : -1;
    elements.candidateImportZone.setAttribute("aria-disabled", String(!canImportCandidate));

    document.querySelectorAll("[data-monitor-role]").forEach((button) => {
      const loaded = Boolean(project?.tracks?.[button.dataset.monitorRole]);
      button.disabled = !loaded;
      button.classList.toggle("is-active", loaded && state.monitorRole === button.dataset.monitorRole && state.auditionMode === "track");
      if (button.dataset.monitorRole === "current_cover" && state.auditionMode === "A") {
        button.classList.toggle("is-active", loaded);
      }
    });

    elements.auditionAButton.classList.toggle("is-active", state.auditionMode === "A");
    elements.auditionBButton.classList.toggle("is-active", state.auditionMode === "B");
    elements.contextAButton.classList.toggle("is-active", state.auditionMode === "contextA");
    elements.contextBButton.classList.toggle("is-active", state.auditionMode === "contextB");
    for (const button of document.querySelectorAll("[data-monitor-role], #auditionAButton, #auditionBButton, #contextAButton, #contextBButton")) {
      button.setAttribute("aria-pressed", String(button.classList.contains("is-active")));
    }
    const playLabel = state.playing ? t("一時停止") : t("再生");
    elements.playButton.setAttribute("aria-label", playLabel);
    elements.playButton.title = playLabel + " (Space)";
    elements.playButton.querySelector("span[aria-hidden]").textContent = state.playing ? "❚❚" : "▶";
    elements.audioStateLabel.textContent = auditionLabel();
    renderVevo2();
  }

  function sessionRepairUnavailableReason() {
    if (state.alignmentEditMode) return t("位置調整中です。確定またはキャンセルしてから修復範囲を選択してください。");
    if (!state.project?.tracks?.current_cover) return t("変換後ボーカルを読み込んでください。");
    if (!state.selection) return t("変換後ボーカル（下段の紫の波形）をドラッグして修復範囲を選択してください。");
    if (state.activeRepairId) return t("保存済みの修復を確認中です。別の箇所を追加するには、変換後ボーカルの波形で新しく範囲を選択してください。");
    if (state.selectionSourceRole !== "current_cover") {
      const source = state.selectionSourceRole === "original_vocal" ? t("元ボーカル（Guide素材）")
        : state.selectionSourceRole === "reference_voice" ? t("補助音声") : t("不明（選択元の記録なし）");
      return t(`${source}の範囲を選択中です。修復対象は下段の紫の変換後ボーカルです。`);
    }
    if (!state.selectionBinding) return t("追加できません。選択範囲と変換後ボーカルの識別情報を照合できません（選択の識別情報なし）。");
    if (!selectionBindingMatchesProject(state.selectionBinding, state.project)) {
      return t("追加できません。選択時と現在のProject／変換後ボーカルの状態が一致しません。");
    }
    if (!state.timebaseReadiness) return t("追加できません。元ボーカル／変換後ボーカルの時間軸確認が未完了です。");
    if (state.timebaseReadiness.reason === "missing_original") {
      return t("Guideなしで手動修復を作成できます。同時刻の修復には元ボーカルを追加してください。");
    }
    if (!state.timebaseReadiness.timebase_compatible) return t("追加できません。元ボーカル／変換後ボーカルの音声仕様が修復条件を満たしていません。");
    return "";
  }

  function sessionRepairNeedsWarning() {
    return Boolean(state.selection && !state.activeRepairId && !state.alignmentEditMode
      && state.selectionSourceRole === "current_cover"
      && (!selectionBindingMatchesProject(state.selectionBinding, state.project)
        || state.timebaseReadiness?.timebase_compatible === false));
  }

  function canUseSelectionForCurrentCover() {
    const span = state.selection;
    return Boolean(state.project?.tracks?.current_cover && span && !state.activeRepairId
      && !state.alignmentEditMode && state.selectionSourceRole === "original_vocal"
      && state.timebaseReadiness?.timebase_compatible
      && Number.isSafeInteger(span.start_sample) && Number.isSafeInteger(span.end_sample)
      && span.start_sample >= 0 && span.end_sample > span.start_sample
      && span.end_sample <= timelineSampleCount());
  }

  function useSelectionForCurrentCover() {
    // Explicit manual coordinate selection, using the existing numeric-input path.
    // Never silently relabel a drag, rebind a stale Cover selection, or save a Repair.
    if (!canUseSelectionForCurrentCover() || state.busyCount > 0) return;
    elements.semanticStartInput.value = String(state.selection.start_sample);
    elements.semanticEndInput.value = String(state.selection.end_sample);
    applySelectionInputs();
    setStatus(t("同じ時刻の範囲を変換後ボーカルの修復対象にしました。まだ追加・生成はしていません。"), "success");
  }

  function resetVevo2Inputs() {
    elements.vevo2OffsetInput.value = "";
    elements.vevo2AlignmentConfirmed.checked = false;
    elements.vevo2TargetConfirmed.checked = false;
    elements.vevo2ExperimentConfirmed.checked = false;
  }

  function renderVevo2() {
    const project = state.project;
    const repair = activeRepair();
    const spans = computedSpans();
    const guideId = repair?.guide_source?.resolved_audio_artifact_id
      || project?.tracks?.original_vocal?.canonical_artifact_id;
    const targetId = repair?.base_current_cover_artifact_id
      || project?.tracks?.current_cover?.canonical_artifact_id;
    // No localStorage/default offset. A changed case invalidates all review input.
    const caseKey = JSON.stringify([project?.project_id, repair?.repair_id, guideId, targetId,
      project?.tracks?.original_vocal?.canonical_artifact_id,
      project?.tracks?.current_cover?.canonical_artifact_id, spans]);
    if (caseKey !== state.vevo2CaseKey) {
      resetVevo2Inputs();
      state.vevo2CaseKey = caseKey;
    }
    const selected = elements.vevo2MethodInput.checked;
    elements.vevo2Panel.hidden = !selected;
    document.querySelectorAll('input[name="repairMethod"]').forEach((input) => {
      input.closest(".method-card").classList.toggle("is-selected", input.checked);
    });
    const sourceLabel = (id) => {
      const artifact = project?.artifacts?.[id];
      const source = Object.values(project?.tracks || {}).find((track) => track?.canonical_artifact_id === id);
      return id ? `${project?.artifacts?.[source?.source_artifact_id]?.original_filename || artifact?.original_filename || "canonical WAV"} · ${id}` : t("未選択");
    };
    elements.vevo2GuideSource.value = sourceLabel(guideId);
    elements.vevo2TargetSource.value = sourceLabel(targetId);
    elements.vevo2RuntimeStatus.textContent = state.vevo2Enabled
      ? t("隔離Vevo2実験が設定済み · 未承認Candidateのみ生成")
      : t("生成は無効です。サーバー起動時に --vevo2-runtime-root で既存の隔離runtimeを指定してください。");
    elements.vevo2FullRenderButton.disabled = !state.selection || state.vevo2Busy;
    const text = elements.vevo2OffsetInput.value.trim();
    const offset = Number(text);
    const validOffset = text !== "" && Number.isSafeInteger(offset) && Math.abs(offset) < timelineSampleCount();
    elements.vevo2OffsetHelp.textContent = validOffset
      ? t(`${offset} sample = ${(offset * 1000 / project.canonical_sample_rate).toFixed(3)} ms（＋はFMを後方へ配置）`)
      : t("自動推定・既定値なし。0の場合も明示入力してください。");
    const full = repair?.spans?.render_span;
    let problem = "";
    if (!state.vevo2Enabled) problem = t("隔離runtime未設定");
    else if (!repair) problem = t("sourceと範囲を指定し、修復リージョンを作成／選択してください。");
    else if (repair.status === "stale_base" || repair.strategy !== "voice_conversion"
        || targetId !== project.tracks.current_cover?.canonical_artifact_id) problem = t("現在のTARGETでリージョンを作成し直してください。");
    else if (!repair.guide_source?.resolved_audio_artifact_id) problem = t("GUIDEを読み込んでリージョンを作成し直してください。");
    else if (!spans || ["semantic_span", "blend_span", "render_span"].some((name) =>
      spans[name].start_sample !== repair.spans[name].start_sample
      || spans[name].end_sample !== repair.spans[name].end_sample)) problem = t("範囲が変更されています。リージョンを作成し直してください。");
    else if (full.start_sample !== 0 || full.end_sample !== timelineSampleCount()
        || full.end_sample > 30 * project.canonical_sample_rate) problem = t("全フレーズrender（30秒以内）が必要です。");
    else if (!validOffset) problem = t("このケースの整数sample offsetを入力してください。");
    else if (!elements.vevo2AlignmentConfirmed.checked || !elements.vevo2ExperimentConfirmed.checked) problem = t("alignment確認と今回1回の実験許可が必要です。");
    elements.vevo2ValidationMessage.textContent = state.vevo2Busy ? t("生成中です。再実行せず完了を待ってください。") : problem;
    elements.generateVevo2Button.disabled = !selected || Boolean(problem) || state.vevo2Busy;
  }

  async function generateVevo2Candidate() {
    renderVevo2();
    if (elements.generateVevo2Button.disabled) return;
    const projectId = state.project.project_id;
    const repair = activeRepair();
    const body = {
      document_revision: state.project.document_revision,
      guide_artifact_id: repair.guide_source.resolved_audio_artifact_id,
      target_artifact_id: repair.base_current_cover_artifact_id,
      spans: computedSpans(), shifted_src: false,
      alignment_offset_samples: Number(elements.vevo2OffsetInput.value),
      experimental_authorized: elements.vevo2ExperimentConfirmed.checked,
      guide_alignment_confirmed: elements.vevo2AlignmentConfirmed.checked,
      target_preservation_confirmed: elements.vevo2TargetConfirmed.checked,
    };
    state.vevo2Busy = true;
    setBusy(true);
    renderVevo2();
    setStatus(t("Vevo2 FM-only Candidateを1回生成しています…"), "busy");
    try {
      const result = await request(`${API}/projects/${projectId}/candidates/${repair.repair_id}/vevo2-fm`, {
        method: "POST", json: body, retried: true, // Never automatically re-submit inference.
      });
      if (state.project?.project_id === projectId) {
        applyProject(result.project);
        await selectCandidate(result.candidate_id);
      }
      showToast(t("Vevo2 Candidateを登録しました"), t("未採用です。既存Audition Bで試聴してください。"));
      setStatus(t("Vevo2生成完了。自動採用・評価はしていません。"), "success");
    } catch (error) {
      handleError(error, t("Vevo2生成を完了できません。自動再試行はしません。通信切断時は再読込でCandidate一覧を確認してください"));
    } finally {
      state.vevo2Busy = false;
      resetVevo2Inputs();
      setBusy(false);
      renderVevo2();
    }
  }

  async function generateLocalVevo2Candidate(repairId) {
    const project = state.project;
    const repair = project?.repairs?.find((item) => item.repair_id === repairId);
    if (!project || !repair || !state.vevo2Enabled || state.vevo2Busy) return;
    const render = repair.spans.render_span;
    if (!window.confirm(
      t(`${repair.label || "選択区間"}のrender ${formatSpan(render)}について、`) +
      t("凍結済みGUIDEとTARGETの対応・今回1回の隔離Vevo2 FM-only実験を確認しますか？\n") +
      t("自動alignment・再試行・採用は行いません。Audition Bは全尺合成ではなくCandidate clipです。")
    )) return;
    state.vevo2Busy = true;
    setBusy(true);
    renderRepairs();
    setStatus(t("局所Vevo2 Candidateを1回生成しています…"), "busy");
    try {
      const result = await request(`${API}/projects/${project.project_id}/candidates/${repairId}/vevo2-fm-local`, {
        method: "POST", retried: true,
        json: { document_revision: project.document_revision,
          head_revision_id: project.history_state.head_revision_id,
          experimental_authorized: true, guide_alignment_confirmed: true, shifted_src: false },
      });
      if (state.project?.project_id === project.project_id) {
        applyProject(result.project);
        selectRepair(repairId);
        await selectCandidate(result.candidate_id);
      }
      showToast(t("局所Candidateを登録しました"), t("未採用です。Audition Bはrender長のCandidate clipです。"));
      setStatus(t("局所生成完了。quality評価・採用は別操作です。"), "success");
    } catch (error) {
      handleError(error, t("局所生成に失敗しました。自動再試行はしません。通信切断時はCandidate一覧を確認してください"));
    } finally {
      state.vevo2Busy = false;
      setBusy(false);
      renderRepairs();
    }
  }

  function openNewProjectDialog() {
    if (!state.token) {
      showToast(t("API未接続"), t("ローカルサーバーを起動してから再試行してください。"), "error");
      return;
    }
    elements.newProjectName.value = `Vocal Repair ${String(state.projects.length + 1).padStart(2, "0")}`;
    elements.newProjectDialog.showModal();
    requestAnimationFrame(() => elements.newProjectName.select());
  }

  async function createProject(event) {
    event.preventDefault();
    const name = elements.newProjectName.value.trim();
    const canonicalSampleRate = Number(elements.newProjectSampleRate.value);
    if (!name) return;
    setBusy(true);
    setStatus(t("プロジェクトを作成しています…"), "busy");
    try {
      const project = await request(`${API}/projects`, {
        method: "POST",
        json: { name, canonical_sample_rate: canonicalSampleRate },
      });
      elements.newProjectDialog.close();
      state.projects.unshift({
        project_id: project.project_id,
        name: project.name,
        canonical_sample_rate: project.canonical_sample_rate,
        updated_at: project.updated_at,
      });
      renderProjectOptions();
      state.waveforms.clear();
      state.candidateWaveforms.clear();
      state.activeRepairId = null;
      state.activeCandidateId = null;
      state.selection = null;
      state.spanOverride = null;
      state.view = { zoom: 1, startSample: 0, endSample: 0 };
      state.playheadSample = 0;
      applyProject(project);
      elements.projectSelect.value = project.project_id;
      showToast(t("プロジェクトを作成しました"), `${project.name} · ${formatRate(project.canonical_sample_rate)}`);
      setStatus(t("Original VocalとCurrent Coverを追加してください。"), "success");
    } catch (error) {
      handleError(error, t("プロジェクトを作成できません"));
    } finally {
      setBusy(false);
    }
  }

  function openTrackPicker(role) {
    if (!state.project) {
      showToast(t("プロジェクトが必要です"), t("先に新規プロジェクトを作成してください。"), "warning");
      return;
    }
    elements.fileInputs.get(role)?.click();
  }

  async function uploadTrack(role, file) {
    if (!state.project) return openNewProjectDialog();
    if (!isWav(file)) {
      showToast(t("PCM16 WAVを選択してください"), t("Phase 1の標準ライブラリ実装はWAVのみ対応します。"), "warning");
      return;
    }
    const projectId = state.project.project_id;
    setBusy(true);
    setStatus(t(`${trackLabel(role)}を取り込んでいます…`), "busy");
    try {
      const project = await request(`${API}/projects/${projectId}/tracks/${role}`, {
        method: "PUT",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
      state.waveforms.delete(role);
      stopPlayback(false);
      applyProject(project);
      await loadWaveform(role);
      showToast(t(`${trackLabel(role)}を追加しました`), file.name);
      setStatus(t(`${trackLabel(role)}のcanonical audioを作成しました。`), "success");
    } catch (error) {
      handleError(error, t(`${trackLabel(role)}を追加できません`));
    } finally {
      setBusy(false);
    }
  }

  async function loadProjectWaveforms() {
    const generation = ++state.waveformGeneration;
    const jobs = TRACKS.map(async ({ role }) => {
      if (!state.project?.tracks?.[role]) {
        state.waveforms.delete(role);
        return;
      }
      await loadWaveform(role, generation);
    });
    await Promise.allSettled(jobs);
  }

  async function loadWaveform(role, generation = state.waveformGeneration) {
    if (!state.project?.tracks?.[role]) return;
    const projectId = state.project.project_id;
    const canvas = elements.canvases.get(role);
    const cssWidth = Math.max(600, Math.round(canvas?.getBoundingClientRect().width || 1200));
    const points = clamp(Math.round(cssWidth * Math.max(1, state.view.zoom)), 1, MAX_WAVEFORM_POINTS);
    const artifactId = state.project.tracks[role].canonical_artifact_id;
    const artifact = state.project.artifacts?.[artifactId];
    const existing = state.waveforms.get(role);
    const sameAudio = artifactId && artifact?.blob_sha256 && existing?.artifactId === artifactId
      && existing.blobSha256 === artifact.blob_sha256 && existing.sampleCount === artifact.audio?.sample_count;
    if (sameAudio && existing.peaks.length >= Math.min(points, existing.sampleCount)) return;
    if (!sameAudio) state.waveforms.delete(role);
    const stillCurrent = () => state.project?.project_id === projectId && generation === state.waveformGeneration
      && artifactId === state.project.tracks?.[role]?.canonical_artifact_id
      && artifact?.blob_sha256 === state.project.artifacts?.[artifactId]?.blob_sha256;
    try {
      const waveform = await request(
        `${API}/projects/${projectId}/waveform/${role}?points=${points}`
      );
      if (!stillCurrent() || !artifactId || waveform.artifact_id !== artifactId
          || waveform.blob_sha256 !== artifact?.blob_sha256) return;
      state.waveforms.set(role, {
        role,
        sampleRate: waveform.sample_rate,
        sampleCount: waveform.sample_count,
        artifactId: waveform.artifact_id,
        blobSha256: waveform.blob_sha256,
        peaks: normalizePeaks(waveform.peaks),
      });
      updateViewBounds();
      drawAll();
    } catch (error) {
      if (!stillCurrent()) return;
      // A failed detail refresh must not invalidate a usable selection binding.
      handleError(error, t(`${trackLabel(role)}の波形を取得できません`), false);
    }
  }

  function selectionBindingMatchesProject(binding, project) {
    const artifactId = project?.tracks?.current_cover?.canonical_artifact_id;
    return Boolean(binding && project && artifactId
      && binding.projectId === project.project_id
      && binding.documentRevision === project.document_revision
      && binding.headRevisionId === project.history_state?.head_revision_id
      && binding.artifactId === artifactId
      && binding.blobSha256 === project.artifacts?.[artifactId]?.blob_sha256);
  }

  function currentCoverSelectionBinding() {
    const waveform = state.waveforms.get("current_cover");
    const project = state.project;
    const artifactId = project?.tracks?.current_cover?.canonical_artifact_id;
    const artifact = project?.artifacts?.[artifactId];
    if (!waveform || !artifact || waveform.artifactId !== artifactId
        || waveform.blobSha256 !== artifact.blob_sha256
        || waveform.sampleCount !== artifact.audio?.sample_count) return null;
    const binding = {projectId: project.project_id, documentRevision: project.document_revision,
      headRevisionId: project.history_state?.head_revision_id, artifactId,
      blobSha256: artifact.blob_sha256};
    return selectionBindingMatchesProject(binding, project) ? binding : null;
  }

  function committedAlignmentOffset() {
    return state.project?.guide_alignment_offset_samples || 0;
  }

  function alignmentAvailability() {
    const project = state.project;
    if (!project) return { enabled: false, reason: t("Projectを選択してください") };
    if (project.repairs?.length) return { enabled: false, reason: t("位置調整は修復箇所を作成する前に行ってください") };
    const originalId = project.tracks?.original_vocal?.canonical_artifact_id;
    const coverId = project.tracks?.current_cover?.canonical_artifact_id;
    const original = project.artifacts?.[originalId]?.audio;
    const cover = project.artifacts?.[coverId]?.audio;
    if (!original || !cover || original.sample_count < 1 || cover.sample_count < 1
        || original.sample_rate !== project.canonical_sample_rate
        || cover.sample_rate !== project.canonical_sample_rate
        || original.channels !== 1 || cover.channels !== 1
        || original.sample_width_bytes !== 2 || cover.sample_width_bytes !== 2) {
      return { enabled: false, reason: t("元ボーカルと変換後ボーカルのcanonical WAVが必要です") };
    }
    return { enabled: !state.alignmentBusy, reason: t("修復用Guideとの位置を合わせます") ,
      originalId, coverId, originalCount: original.sample_count, coverCount: cover.sample_count };
  }

  function alignmentOffsetBounds(availability) {
    return { min: 1 - availability.coverCount, max: availability.originalCount - 1 };
  }

  function visualAlignmentOffsetSamples() {
    return state.alignmentDrag?.previewOffsetSamples ?? state.alignmentDraftOffsetSamples ?? committedAlignmentOffset();
  }

  function monitorAlignmentOffsetSamples() {
    return state.alignmentEditMode ? visualAlignmentOffsetSamples() : committedAlignmentOffset();
  }

  function enterAlignmentEditMode() {
    if (state.alignmentEditMode || !alignmentAvailability().enabled) return;
    stopPlayback(false);
    state.drag = null;
    state.selection = null;
    state.selectionSourceRole = null;
    state.selectionBinding = null;
    state.spanOverride = null;
    state.alignmentEditMode = true;
    state.alignmentDraftOffsetSamples = committedAlignmentOffset();
    state.alignmentConfirmed = false;
    renderProject();
  }

  function leaveAlignmentEditMode(redraw = true) {
    cancelAlignmentDrag();
    state.alignmentEditMode = false;
    state.alignmentDraftOffsetSamples = null;
    state.alignmentConfirmed = false;
    if (redraw) renderProject();
  }

  function setAlignmentDraft(offset) {
    if (!state.alignmentEditMode || state.alignmentDrag || !alignmentAvailability().enabled
        || !Number.isSafeInteger(offset)) return;
    const bounds = alignmentOffsetBounds(alignmentAvailability());
    if (offset < bounds.min || offset > bounds.max) {
      showToast(t("位置を調整できません"), t("元ボーカルと重なる位置を指定してください"), "error");
      return;
    }
    stopPlayback(false);
    state.alignmentDraftOffsetSamples = offset;
    if (offset !== committedAlignmentOffset()) state.alignmentConfirmed = false;
    renderAlignment();
    drawAll();
  }

  function renderAlignment() {
    const availability = alignmentAvailability();
    const offset = state.alignmentEditMode ? visualAlignmentOffsetSamples() : committedAlignmentOffset();
    const dirty = state.alignmentEditMode && offset !== committedAlignmentOffset();
    const rate = state.project?.canonical_sample_rate || 48_000;
    const ms = (offset * 1000 / rate).toFixed(3);
    const signedMs = offset > 0 ? `+${ms}` : ms;
    elements.alignmentBadge.textContent = t(`位置: ${signedMs} ms`);
    elements.alignmentBadge.title = `${offset > 0 ? "+" : ""}${offset} samples`;
    elements.alignmentExact.textContent = `${offset > 0 ? "+" : ""}${offset} samples`;
    elements.alignmentState.textContent = state.alignmentEditMode
      ? dirty ? t("未確定") : state.alignmentConfirmed ? t("確定済み") : t("位置合わせ中")
      : t("位置合わせを反映した修復表示");
    elements.alignmentState.className = `alignment-state${dirty ? " is-dirty" : state.alignmentConfirmed ? " is-confirmed" : ""}`;
    elements.alignmentHelp.textContent = state.alignmentEditMode
      ? t("変換後ボーカルを元ボーカルに合わせてください。確定またはキャンセル後に修復範囲を選べます。")
      : availability.enabled ? t("変換後ボーカル上端を掴み、元ボーカルとの位置を合わせます。")
        : availability.reason;
    elements.alignmentGrip.disabled = !availability.enabled;
    elements.alignmentGrip.title = availability.reason;
    elements.alignmentStart.hidden = state.alignmentEditMode;
    elements.alignmentStart.disabled = !availability.enabled;
    elements.alignmentSamples.disabled = !availability.enabled || !state.alignmentEditMode || Boolean(state.alignmentDrag);
    elements.alignmentApply.disabled = !availability.enabled || !state.alignmentEditMode || Boolean(state.alignmentDrag);
    elements.alignmentReset.disabled = !availability.enabled || !state.alignmentEditMode
      || Boolean(state.alignmentDrag) || offset === 0;
    elements.alignmentConfirm.hidden = !state.alignmentEditMode;
    elements.alignmentCancel.hidden = !state.alignmentEditMode;
    elements.alignmentExit.hidden = !state.alignmentEditMode;
    elements.alignmentConfirm.disabled = !availability.enabled || !dirty || Boolean(state.alignmentDrag);
    elements.alignmentCancel.disabled = state.alignmentBusy;
    elements.alignmentExit.disabled = state.alignmentBusy || dirty;
    elements.alignmentSamples.value = String(offset);
  }

  function cancelAlignmentDrag() {
    const drag = state.alignmentDrag;
    if (!drag) return;
    state.alignmentDrag = null;
    try { elements.alignmentGrip.releasePointerCapture(drag.pointerId); } catch { /* already released */ }
    elements.alignmentGrip.classList.remove("is-grabbing");
    renderAlignment();
    drawRuler();
    drawWaveform("original_vocal");
    drawWaveform("current_cover");
    drawWaveform("reference_voice");
  }

  function beginAlignmentDrag(event) {
    const availability = alignmentAvailability();
    if (!availability.enabled || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    if (!state.alignmentEditMode) enterAlignmentEditMode();
    else stopPlayback(false);
    const canvas = elements.canvases.get("current_cover");
    const rect = canvas.getBoundingClientRect();
    const offset = state.alignmentDraftOffsetSamples;
    state.alignmentDrag = { pointerId: event.pointerId, startClientX: event.clientX,
      startOffsetSamples: offset, previewOffsetSamples: offset, crossedThreshold: false,
      viewLength: state.view.endSample - state.view.startSample,
      canvasWidth: timelineCanvasGeometry(rect.width).audioWidth,
      zeroHighlighted: offset === 0, minOffset: 1 - availability.coverCount,
      maxOffset: availability.originalCount - 1 };
    elements.alignmentGrip.setPointerCapture(event.pointerId);
    elements.alignmentGrip.classList.add("is-grabbing");
    drawRuler();
    drawWaveform("original_vocal");
    drawWaveform("reference_voice");
  }

  function updateAlignmentDrag(event) {
    const drag = state.alignmentDrag;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const deltaPixels = event.clientX - drag.startClientX;
    if (Math.abs(deltaPixels) >= MIN_DRAG_PIXELS) drag.crossedThreshold = true;
    if (!drag.crossedThreshold) return;
    const deltaSamples = Math.round(deltaPixels * drag.viewLength / Math.max(1, drag.canvasWidth));
    const rawOffset = clamp(drag.startOffsetSamples + deltaSamples, drag.minOffset, drag.maxOffset);
    const distanceFromZeroPixels = Math.abs(rawOffset) * drag.canvasWidth / Math.max(1, drag.viewLength);
    drag.previewOffsetSamples = distanceFromZeroPixels <= 6 ? 0 : rawOffset;
    const zeroHighlighted = drag.previewOffsetSamples === 0;
    if (zeroHighlighted !== drag.zeroHighlighted) {
      drag.zeroHighlighted = zeroHighlighted;
      drawRuler();
      drawWaveform("original_vocal");
      drawWaveform("reference_voice");
    }
    renderAlignment();
    drawWaveform("current_cover");
  }

  function finishAlignmentDrag(event) {
    const drag = state.alignmentDrag;
    if (!drag || drag.pointerId !== event.pointerId) return;
    updateAlignmentDrag(event);
    const offset = drag.crossedThreshold ? drag.previewOffsetSamples : drag.startOffsetSamples;
    if (offset !== state.alignmentDraftOffsetSamples) state.alignmentConfirmed = false;
    state.alignmentDraftOffsetSamples = offset;
    cancelAlignmentDrag();
    renderAlignment();
  }

  async function submitAlignment(offset, snapshot = state.project) {
    if (state.alignmentBusy || !state.alignmentEditMode || state.alignmentDrag
        || !snapshot || state.project !== snapshot || !alignmentAvailability().enabled
        || !Number.isSafeInteger(offset) || offset !== state.alignmentDraftOffsetSamples) return;
    const originalId = snapshot.tracks.original_vocal.canonical_artifact_id;
    const coverId = snapshot.tracks.current_cover.canonical_artifact_id;
    const original = snapshot.artifacts[originalId];
    const cover = snapshot.artifacts[coverId];
    const bounds = alignmentOffsetBounds(alignmentAvailability());
    if (offset < bounds.min || offset > bounds.max) {
      showToast(t("位置を調整できません"), t("元ボーカルと重なる位置を指定してください"), "error");
      return;
    }
    if (offset === committedAlignmentOffset()) return;
    state.alignmentBusy = true;
    stopPlayback(false);
    renderAlignment();
    try {
      const project = await request(`${API}/projects/${encodeURIComponent(snapshot.project_id)}/alignment`, {
        method: "POST", json: {
          expected_document_revision: snapshot.document_revision,
          expected_head_revision_id: snapshot.history_state.head_revision_id,
          expected_original_vocal_artifact_id: originalId,
          expected_original_vocal_blob_sha256: original.blob_sha256,
          expected_current_cover_artifact_id: coverId,
          expected_current_cover_blob_sha256: cover.blob_sha256,
          guide_alignment_offset_samples: offset,
        },
      });
      if (state.project !== snapshot) return;
      state.alignmentDraftOffsetSamples = project.guide_alignment_offset_samples;
      state.alignmentConfirmed = true;
      applyProject(project);
      setStatus(t("Guideとの位置合わせを更新しました。"), "success");
    } catch (error) {
      if (state.project?.project_id === snapshot.project_id && error.status === 409) {
        await loadProject(snapshot.project_id);
      }
      handleError(error, t("位置を調整できません"));
    } finally {
      state.alignmentBusy = false;
      renderAlignment();
    }
  }

  function applyAlignmentSamples(event) {
    event.preventDefault();
    const text = elements.alignmentSamples.value.trim();
    const offset = Number(text);
    if (!text || !Number.isSafeInteger(offset)) {
      showToast(t("整数sampleを入力してください"), "", "error");
      return;
    }
    setAlignmentDraft(offset);
  }

  function beginSelectionDrag(event) {
    if (event.isPrimary === false || (event.button !== undefined && event.button !== 0)) return;
    cancelSelectionDrag();
    if (state.alignmentEditMode) return;
    if (!state.project?.tracks?.current_cover || timelineSampleCount() <= 0) {
      showToast(t("Current Coverが必要です"), t("Repair Baseを追加してから範囲を選択してください。"), "warning");
      return;
    }
    const canvas = event.currentTarget;
    if (!pointerInProjectAudio(event, canvas)) return;
    const sample = sampleFromPointer(event, canvas);
    state.drag = {
      canvas,
      pointerId: event.pointerId,
      anchorSample: sample,
      currentSample: sample,
      startX: event.clientX,
      moved: false,
    };
    canvas.setPointerCapture(event.pointerId);
  }

  function updateSelectionDrag(event) {
    if (!state.drag || state.drag.pointerId !== event.pointerId) return;
    // A missed pointerup must not turn a later hover into an old-track selection.
    if (event.buttons === 0) { cancelSelectionDrag(); return; }
    if (event.currentTarget && event.currentTarget !== state.drag.canvas) return;
    const sample = sampleFromPointer(event, state.drag.canvas);
    state.drag.currentSample = sample;
    if (Math.abs(event.clientX - state.drag.startX) >= MIN_DRAG_PIXELS) state.drag.moved = true;
    if (!state.drag.moved || sample === state.drag.anchorSample) return;
    if (!state.drag.selectionStarted) {
      state.drag.selectionStarted = true;
      if (["B", "contextA", "contextB"].includes(state.auditionMode) || state.contextBusy) {
        stopPlayback(false);
        clearContextAudio();
        state.auditionMode = "A";
        state.monitorRole = "current_cover";
      }
    }
    state.selectionSourceRole = state.drag.canvas.dataset.role;
    state.selectionBinding = state.selectionSourceRole === "current_cover" ? currentCoverSelectionBinding() : null;
    state.activeRepairId = null;
    state.activeCandidateId = null;
    state.spanOverride = null;
    state.selection = orderedSpan(state.drag.anchorSample, sample);
    state.playheadSample = state.selection.start_sample;
    renderProject();
  }

  function finishSelectionDrag(event) {
    if (!state.drag || state.drag.pointerId !== event.pointerId) return;
    if (event.currentTarget && event.currentTarget !== state.drag.canvas) return;
    const drag = state.drag;
    state.drag = null;
    try { drag.canvas.releasePointerCapture(event.pointerId); } catch { /* already released */ }
    if (!drag.moved) {
      seekTimeline(drag.anchorSample);
      return;
    }
    if (state.selection) {
      elements.repairLabelInput.value = "";
      elements.targetTextInput.value = "";
      showToast(t("修復範囲を選択しました"), `${formatSpan(state.selection)} · ${formatDurationSamples(spanLength(state.selection))}`);
    }
  }

  function cancelSelectionDrag(event) {
    const drag = state.drag;
    if (!drag) return;
    if (event?.pointerId !== undefined && (event.pointerId !== drag.pointerId
        || (event.currentTarget && event.currentTarget !== drag.canvas))) return;
    state.drag = null;
    try { drag.canvas.releasePointerCapture(drag.pointerId); } catch { /* already released */ }
  }

  function seekTimeline(requestedSample) {
    let source = playableSource();
    if (!source) return;
    const sourceRange = playbackRange(source);
    const leaveAuditionWindow = source.kind !== "track" && sourceRange
      && (requestedSample < sourceRange.start_sample || requestedSample >= sourceRange.end_sample);
    const resumeFullPlayback = leaveAuditionWindow && Boolean(state.playing || state.audio);
    if (leaveAuditionWindow) {
      // Main-timeline navigation outside a preview returns to the full track.
      stopPlayback(false);
      state.auditionMode = "A";
      state.monitorRole = "current_cover";
      clearContextAudio();
      clearSelection(false, true);
      source = playableSource();
      if (!source) return;
    }
    // Within a clip/context, the explicit audition window remains unchanged.
    if (source.kind === "track" && state.selection) clearSelection(false, true);
    const range = playbackRange(source);
    if (!range || range.end_sample <= range.start_sample) return;
    const sample = clamp(requestedSample, range.start_sample, range.end_sample - 1);
    if (resumeFullPlayback) {
      playFrom(sample);
    } else if (state.playing && state.audio?.readyState >= 1) {
      try {
        state.audio.currentTime = Math.max(0, projectSampleToAudioSeconds(sample, source));
        state.playbackEndSample = range.end_sample;
      } catch (error) {
        handleError(error, t("再生位置を移動できません"));
        return;
      }
    } else if (state.audio) {
      // Replace an in-flight start so its old position cannot win later.
      playFrom(sample);
    }
    state.playheadSample = sample;
    state.playbackStartSample = sample;
    renderProject();
  }

  function selectRepair(repairId) {
    const repair = (state.project?.repairs || []).find((item) => item.repair_id === repairId);
    if (!repair?.spans?.semantic_span) return;
    stopPlayback(false);
    clearContextAudio();
    state.activeRepairId = repairId;
    state.activeCandidateId = null;
    state.reviewSelectionId = null;
    state.reviewMode = false;
    state.selection = { ...repair.spans.semantic_span };
    state.selectionSourceRole = null;
    state.selectionBinding = null;
    state.spanOverride = copySpans(repair.spans);
    state.playheadSample = repair.spans.semantic_span.start_sample;
    elements.repairLabelInput.value = repair.label || "";
    elements.issueTypeSelect.value = repair.issue_type || "pronunciation";
    elements.targetTextInput.value = repair.target_text || "";
    deriveControlMargins(repair.spans);
    revealSpan(repair.spans.render_span);
    renderProject();
  }

  function hasTransientRepairSelection() {
    return Boolean(state.project && state.selection && !state.activeRepairId && !state.alignmentEditMode);
  }

  function cancelTransientRepairSelection() {
    if (!hasTransientRepairSelection()) return false;
    cancelSelectionDrag();
    clearSelection(true, true);
    setStatus(t("選択範囲を取り消しました。"), "success");
    return true;
  }

  function clearSelection(shouldRender = true, preservePlayback = false) {
    if (!preservePlayback) {
      stopPlayback(false);
      clearContextAudio();
    }
    state.selection = null;
    state.selectionSourceRole = null;
    state.selectionBinding = null;
    state.spanOverride = null;
    state.activeRepairId = null;
    state.activeCandidateId = null;
    state.reviewSelectionId = null;
    state.reviewMode = false;
    elements.repairLabelInput.value = "";
    elements.targetTextInput.value = "";
    if (shouldRender) renderProject();
  }

  function applySelectionInputs() {
    if (!state.project) return;
    const start = Number(elements.semanticStartInput.value);
    const end = Number(elements.semanticEndInput.value);
    const total = timelineSampleCount();
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > total) {
      showToast(t("sample範囲が不正です"), `0 ≤ start < end ≤ ${total.toLocaleString("ja-JP")}`, "warning");
      renderSelection();
      return;
    }
    if (["B", "contextA", "contextB"].includes(state.auditionMode) || state.contextBusy) {
      stopPlayback(false);
      clearContextAudio();
      state.auditionMode = "A";
      state.monitorRole = "current_cover";
    }
    state.selection = { start_sample: start, end_sample: end };
    state.selectionSourceRole = "current_cover";
    state.selectionBinding = currentCoverSelectionBinding();
    state.spanOverride = null;
    state.activeRepairId = null;
    state.activeCandidateId = null;
    state.reviewSelectionId = null;
    state.reviewMode = false;
    state.playheadSample = start;
    renderProject();
  }

  function handleSpanControlChange() {
    const renderMs = Math.max(0, Number(elements.renderContextInput.value) || 0);
    let blendMs = Math.max(0, Number(elements.blendMarginInput.value) || 0);
    if (blendMs > renderMs) {
      blendMs = renderMs;
      elements.blendMarginInput.value = String(blendMs);
    }
    state.spanOverride = null;
    renderSelection();
    renderVevo2();
    drawAll();
  }

  function computedSpans() {
    if (!state.selection || !state.project) return null;
    if (state.spanOverride) return copySpans(state.spanOverride);
    const rate = state.project.canonical_sample_rate;
    const total = timelineSampleCount();
    const renderPadding = Math.round((Math.max(0, Number(elements.renderContextInput.value) || 0) * rate) / 1000);
    const blendPadding = Math.min(
      renderPadding,
      Math.round((Math.max(0, Number(elements.blendMarginInput.value) || 0) * rate) / 1000)
    );
    return {
      semantic_span: { ...state.selection },
      blend_span: {
        start_sample: clamp(state.selection.start_sample - blendPadding, 0, total),
        end_sample: clamp(state.selection.end_sample + blendPadding, 0, total),
      },
      render_span: {
        start_sample: clamp(state.selection.start_sample - renderPadding, 0, total),
        end_sample: clamp(state.selection.end_sample + renderPadding, 0, total),
      },
    };
  }

  async function createRepair(requireTimebaseCompatible = false) {
    const spans = computedSpans();
    if (!state.project || !spans) return;
    const localProfile = requireTimebaseCompatible && elements.sessionVevo2LocalProfile?.checked === true;
    const renderMs = localProfile ? Number(elements.renderContextInput.value) : 0;
    const blendMs = localProfile ? Number(elements.blendMarginInput.value) : 0;
    if (localProfile && (!elements.renderContextInput.value.trim() || !elements.blendMarginInput.value.trim()
        || !Number.isInteger(renderMs) || !Number.isInteger(blendMs)
        || renderMs < 0 || renderMs > 2000 || blendMs < 0 || blendMs > 500 || blendMs > renderMs)) {
      showToast(t("Local Vevo2用の余白値が不正です"), t("整数msのrender/blend余白を指定してください。"), "warning");
      return;
    }
    if (requireTimebaseCompatible && (!state.timebaseReadiness?.timebase_compatible
        || state.selectionSourceRole !== "current_cover" || state.activeRepairId
        || !selectionBindingMatchesProject(state.selectionBinding, state.project))) {
      showToast(t("Session Repairを作成できません"), t("Current Coverで範囲を選択し、timebase互換を確認してください。"), "warning");
      return;
    }
    const beforeIds = new Set((state.project.repairs || []).map((repair) => repair.repair_id));
    const label = elements.repairLabelInput.value.trim() || t(`選択区間 ${formatCompactTime(spans.semantic_span.start_sample)}`);
    setBusy(true);
    setStatus(t("修復リージョンを作成しています…"), "busy");
    try {
      const project = await request(`${API}/projects/${state.project.project_id}/repairs`, {
        method: "POST",
        json: {
          label,
          issue_type: elements.issueTypeSelect.value,
          target_text: elements.targetTextInput.value.trim(),
          strategy: "voice_conversion",
          spans,
          ...(localProfile ? {generation_profile: "vevo2_local",
            span_controls: {render_context_ms: renderMs, blend_margin_ms: blendMs}} : {}),
          ...(requireTimebaseCompatible ? {
            require_timebase_compatible: true,
            expected_document_revision: state.selectionBinding.documentRevision,
            expected_head_revision_id: state.selectionBinding.headRevisionId,
            expected_current_cover_artifact_id: state.selectionBinding.artifactId,
            expected_current_cover_blob_sha256: state.selectionBinding.blobSha256,
          } : {}),
        },
      });
      const created = (project.repairs || []).find((repair) => !beforeIds.has(repair.repair_id));
      applyProject(project);
      if (created) selectRepair(created.repair_id);
      showToast(t("修復リージョンを作成しました"), label);
      setStatus(t("Candidateを読み込むか、選択した方式で生成できます。"), "success");
    } catch (error) {
      handleError(error, t("修復リージョンを作成できません"));
    } finally {
      setBusy(false);
    }
  }

  async function cancelDraftRepair(repairId) {
    const project = state.project;
    const repair = project?.repairs?.find((item) => item.repair_id === repairId);
    if (!repair || !canCancelDraftRepair(repair)) return;
    if (!window.confirm(t(`${repair.label || "選択区間"}を取り消しますか？\nCandidate・音声ファイルは削除しません。`))) return;
    const projectId = project.project_id;
    setBusy(true);
    setStatus(t("修復リージョンを取り消しています…"), "busy");
    try {
      await request(`${API}/projects/${encodeURIComponent(projectId)}/repairs/${encodeURIComponent(repairId)}/cancel`, {
        method: "POST",
        json: {expected_document_revision: project.document_revision,
          expected_head_revision_id: project.history_state.head_revision_id},
      });
      const current = await request(`${API}/projects/${encodeURIComponent(projectId)}`);
      clearSelection(false);
      applyProject(current);
      showToast(t("修復リージョンを取り消しました"), t("範囲を選び直して新しいRepairを作成できます。"));
      setStatus(t("Repair一覧を更新しました。"), "success");
    } catch (error) {
      handleError(error, t("修復リージョンを取り消せません"));
    } finally {
      setBusy(false);
    }
  }

  async function createSelectionClip() {
    const spans = computedSpans();
    if (!state.project || !spans) return;
    setBusy(true);
    setStatus(t("Render範囲をクリップ化しています…"), "busy");
    try {
      const project = await request(`${API}/projects/${state.project.project_id}/clips`, {
        method: "POST",
        json: { span: spans.render_span },
      });
      applyProject(project);
      showToast(t("クリップを作成しました"), formatSpan(spans.render_span));
      setStatus(t("非破壊クリップをartifact storeへ保存しました。"), "success");
    } catch (error) {
      handleError(error, t("クリップを作成できません"));
    } finally {
      setBusy(false);
    }
  }

  function openCandidatePicker() {
    if (!state.activeRepairId) {
      showToast(t("修復リージョンを選択してください"), t("CandidateはRepairへ関連付けて保存します。"), "warning");
      return;
    }
    elements.candidateFileInput.click();
  }

  async function importCandidate(file) {
    if (!state.project || !state.activeRepairId) return openCandidatePicker();
    if (!isWav(file)) {
      showToast(t("PCM16 WAVを選択してください"), t("CandidateはWAVで読み込んでください。"), "warning");
      return;
    }
    const repairId = state.activeRepairId;
    const beforeIds = new Set((state.project.candidates || []).map((candidate) => candidate.candidate_id));
    setBusy(true);
    setStatus(t("Candidateを検証・取り込み中です…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${state.project.project_id}/candidates/${repairId}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Filename": encodeURIComponent(file.name),
          },
          body: file,
        }
      );
      const created = (project.candidates || []).find((candidate) => !beforeIds.has(candidate.candidate_id));
      applyProject(project);
      if (created) {
        state.activeRepairId = repairId;
        // The server may resample, downmix, or crop a full-length upload to the
        // canonical render span. Always preview that canonical artifact.
        await selectCandidate(created.candidate_id);
      }
      showToast(t("Candidateを読み込みました"), file.name);
      setStatus(t("A/BでCurrent Coverと比較できます。"), "success");
    } catch (error) {
      handleError(error, t("Candidateを読み込めません"));
    } finally {
      setBusy(false);
    }
  }

  async function selectCandidate(candidateId) {
    const candidate = (state.project?.candidates || []).find((item) => item.candidate_id === candidateId);
    if (!candidate) return;
    if (state.volumeDraft && state.volumeDraft.candidateId !== candidateId) resetCandidateVolume();
    else if (state.volumeDraft) { clearTimeout(state.volumeTimer); ++state.volumeGeneration; state.volumeBusy = false; }
    stopPlayback(false);
    clearContextAudio();
    state.activeCandidateId = candidateId;
    if (candidate.repair_id !== state.activeRepairId) {
      state.activeRepairId = candidate.repair_id;
      const repair = activeRepair();
      if (repair?.spans) {
        state.selection = { ...repair.spans.semantic_span };
        state.spanOverride = copySpans(repair.spans);
      }
    }
    state.auditionMode = "B";
    state.playheadSample = candidate.render_span.start_sample;
    renderProject();
    await loadCandidateWaveform(candidateId);
  }

  async function loadCandidateWaveform(candidateId) {
    if (state.candidateWaveforms.has(candidateId)) {
      drawCandidatePreview();
      return;
    }
    try {
      const response = await request(
        `${API}/projects/${state.project.project_id}/candidates/${candidateId}/audio`
      );
      const buffer = await response.arrayBuffer();
      const decoded = await decodeAudioPeaks(buffer, 1600);
      if (!state.project?.candidates?.some((item) => item.candidate_id === candidateId)) return;
      state.candidateWaveforms.set(candidateId, decoded);
      drawCandidatePreview();
    } catch (error) {
      handleError(error, t("Candidate previewを作成できません"), false);
    }
  }

  async function adoptCandidate() {
    const candidate = activeCandidate();
    if (!candidate || !state.project) return;
    if (state.volumeDraft?.candidateId === candidate.candidate_id && (state.volumeDraft.gainDb !== 0 || state.volumeBusy)) {
      showToast(t("先にこの音量で候補を保存してください"), t("未保存の音量調整は元候補のAdoptには反映されません。"), "warning");
      return;
    }
    const projectId = state.project.project_id;
    const snapshot = { document_revision: state.project.document_revision,
      head_revision_id: state.project.history_state.head_revision_id };
    const conflictReason = candidateAdoptionConflictReason(candidate.candidate_id);
    if (conflictReason) { showToast(t("この候補は同時採用できません"), conflictReason, "warning"); return; }
    const overlap = candidateMarginOverlap(candidate.candidate_id);
    if (overlap.resolvable && !window.confirm(
      t("近くの採用済み修復を残して、この候補も採用しますか？\n")
      + t("つなぎ余白が重なる部分は両候補が混合されます。Context Bで聴いた完成形を採用します。")
    )) return;
    setBusy(true);
    setStatus(t("Candidateを非破壊採用しています…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${projectId}/adoptions/${candidate.candidate_id}`,
        { method: "POST", json: { ...snapshot, resolve_margin_overlap: overlap.resolvable } }
      );
      applyProject(project);
      showToast(t("Candidateを採用しました"), t("Current Coverは上書きされていません。"), "success");
      setStatus(t("Composition Revisionを更新しました。"), "success");
    } catch (error) {
      handleError(error, t("Candidateを採用できません"));
    } finally {
      setBusy(false);
    }
  }

  function resetCandidateVolume() {
    clearTimeout(state.volumeTimer);
    ++state.volumeGeneration;
    state.volumeDraft = null;
    state.volumeBusy = false;
  }

  function renderCandidateVolume() {
    const candidate = activeCandidate(), project = state.project;
    const allowed = candidate && project && candidate.producer?.kind !== "no_op"
      && !isCandidateRejected(candidate.candidate_id) && !isCandidateAdopted(candidate.candidate_id)
      && !(project.adoptions || []).some((item) => item.repair_id === candidate.repair_id)
      && !candidateAdoptionConflictReason(candidate.candidate_id)
      && activeCandidateQualitySummaries().length === 0;
    elements.candidateVolumePanel.hidden = !allowed;
    if (!allowed) { if (state.volumeDraft) resetCandidateVolume(); return; }
    if (!state.volumeDraft || state.volumeDraft.candidateId !== candidate.candidate_id
        || !contextBindingMatchesProject(state.volumeDraft, project)) {
      resetCandidateVolume();
      state.volumeDraft = {projectId: project.project_id, candidateId: candidate.candidate_id,
        revision: project.document_revision, head: project.history_state.head_revision_id,
        gainDb: 0, previewGainDb: null, error: ""};
    }
    const draft = state.volumeDraft;
    elements.candidateVolumeDb.value = draft.gainDb;
    elements.candidateVolumeRange.value = draft.gainDb;
    for (const key of ["candidateVolumeDb", "candidateVolumeRange", "candidateVolumeDown", "candidateVolumeUp",
      "candidateVolumeAuto", "candidateVolumeReset", "candidateVolumePlay"]) {
      elements[key].disabled = state.busyCount > 0;
    }
    elements.candidateVolumeSave.disabled = state.busyCount > 0 || state.volumeBusy
      || draft.gainDb === 0 || draft.previewGainDb !== draft.gainDb;
    elements.candidateVolumeStatus.textContent = draft.error || (state.volumeBusy
      ? t("調整したBを準備中…（保存・採用はしません）")
      : draft.previewGainDb === draft.gainDb
        ? t(`Bは ${draft.gainDb >= 0 ? "+" : ""}${draft.gainDb.toFixed(1)} dB。未保存・未採用です。よければ候補を保存してください。`)
        : t("スライダー／±0.5 dBで調整 → Bを試聴 → この音量で候補を保存。調整だけでは保存も採用もされません。"));
  }

  function changeCandidateVolume(value) {
    const draft = state.volumeDraft;
    if (!draft || state.busyCount > 0) return;
    const gain = Number(value);
    if (String(value).trim() === "" || !Number.isFinite(gain) || gain < -24 || gain > 24) {
      draft.previewGainDb = null;
      draft.error = t("音量は-24〜+24 dBで入力してください。");
      clearTimeout(state.volumeTimer);
      ++state.volumeGeneration;
      state.volumeBusy = false;
      renderCandidateVolume();
      return;
    }
    draft.gainDb = Math.round(gain * 10) / 10;
    draft.previewGainDb = null;
    draft.error = "";
    ++state.volumeGeneration;
    state.volumeBusy = true;
    clearTimeout(state.volumeTimer);
    renderCandidateVolume();
    updateControls();
    state.volumeTimer = setTimeout(() => previewCandidateVolume(draft.gainDb, false), 180);
  }

  async function previewCandidateVolume(gainDb, forcePlay) {
    const draft = state.volumeDraft, candidate = activeCandidate(), project = state.project;
    if (!draft || !candidate || !project || state.busyCount > 0 || state.contextBusy
        || draft.candidateId !== candidate.candidate_id || !contextBindingMatchesProject(draft, project)) return;
    clearTimeout(state.volumeTimer);
    const ticket = ++state.volumeGeneration, playbackGeneration = state.playbackGeneration;
    draft.previewGainDb = null;
    draft.error = "";
    state.volumeBusy = true;
    renderCandidateVolume();
    try {
      const payload = {document_revision: draft.revision, head_revision_id: draft.head};
      if (gainDb !== null) payload.gain_db = gainDb;
      const result = await request(`${API}/projects/${draft.projectId}/candidates/${draft.candidateId}/volume-preview`,
        {method: "POST", json: payload, responseType: "volume-preview"});
      const latest = await request(`${API}/projects/${draft.projectId}`);
      if (ticket !== state.volumeGeneration || playbackGeneration !== state.playbackGeneration) return;
      if (!contextBindingMatchesProject(draft, latest) || !contextBindingMatchesProject(draft, state.project)
          || state.activeCandidateId !== draft.candidateId) {
        throw new ApiError(t("Projectが更新されました。再読込してから音量を調整してください"), "STALE_CONTEXT", 409);
      }
      const sample = currentPlaybackSample();
      const resume = forcePlay || (state.playing && ["B", "contextB"].includes(state.auditionMode));
      const render = candidate.render_span;
      stopPlayback(false);
      clearContextAudio();
      state.contextAudio = {projectId: draft.projectId, candidateId: draft.candidateId,
        revision: draft.revision, head: draft.head, render: {...render},
        aUrl: null, bUrl: URL.createObjectURL(result.blob), volumeGainDb: result.gainDb};
      draft.gainDb = result.gainDb;
      draft.previewGainDb = result.gainDb;
      state.auditionMode = "contextB";
      state.monitorRole = "current_cover";
      state.playheadSample = sample >= render.start_sample && sample < render.end_sample ? sample : render.start_sample;
      renderProject();
      if (resume) await playFrom(state.playheadSample);
    } catch (error) {
      if (ticket !== state.volumeGeneration || playbackGeneration !== state.playbackGeneration) return;
      draft.error = error.message;
      clearContextAudio();
      handleError(error, t("この音量では試聴できません。保存・採用はしていません"));
    } finally {
      if (ticket === state.volumeGeneration) {
        state.volumeBusy = false;
        // Candidate-row Adopt availability also depends on volumeBusy/gainDb.
        renderCandidates();
        updateControls();
      }
    }
  }

  async function matchCandidateVolume(candidateId) {
    const project = state.project;
    const draft = state.volumeDraft;
    if (!project || state.busyCount > 0 || state.volumeBusy || !draft
        || draft.candidateId !== candidateId || !contextBindingMatchesProject(draft, project)
        || draft.gainDb === 0 || draft.previewGainDb !== draft.gainDb) return;
    stopPlayback(false);
    setBusy(true);
    renderCandidates();
    setStatus(t("試聴した音量で候補を保存しています…"), "busy");
    try {
      const beforeIds = new Set(project.candidates.map((item) => item.candidate_id));
      const updated = await request(
        `${API}/projects/${project.project_id}/candidates/${candidateId}/match-volume`,
        { method: "POST", json: { document_revision: project.document_revision,
          head_revision_id: project.history_state.head_revision_id, gain_db: draft.gainDb } }
      );
      const created = updated.candidates.find((item) => !beforeIds.has(item.candidate_id));
      applyProject(updated);
      if (created) await selectCandidate(created.candidate_id);
      showToast(t("試聴した音量の候補を保存しました"), t("調整前は一覧で畳んで残しています。この候補をAdoptすると調整音量が反映されます。"));
      setStatus(t("音量補正済み・未採用。Bで確認してからAdoptしてください。"), "success");
    } catch (error) {
      handleError(error, t("音量調整を保存できません"));
    } finally {
      setBusy(false);
      renderCandidates();
    }
  }

  async function rejectCandidate(candidateId) {
    const project = state.project;
    if (!project || isCandidateRejected(candidateId) || isCandidateAdopted(candidateId)) return;
    setBusy(true);
    setStatus(t("Candidateの不採用を記録しています…"), "busy");
    try {
      const updated = await request(
        `${API}/projects/${project.project_id}/candidates/${candidateId}/reject`,
        { method: "POST", json: { document_revision: project.document_revision,
          head_revision_id: project.history_state.head_revision_id } }
      );
      applyProject(updated);
      showToast(t("CandidateをRejectしました"), t("取り消す場合はUndoを使ってください。"), "success");
      setStatus(t("Candidateは未採用のまま保存されています。"), "success");
    } catch (error) {
      handleError(error, t("CandidateをRejectできません"));
    } finally {
      setBusy(false);
    }
  }

  async function runQualityWorkflow() {
    if (!state.project || !state.activeRepairId) return;
    const repairId = state.activeRepairId;
    setBusy(true);
    setStatus(t("Candidate品質をmodel-free評価しています…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${state.project.project_id}/quality/workflows/${repairId}`,
        { method: "POST", json: {} }
      );
      applyProject(project);
      state.activeRepairId = repairId;
      const noOpId = latestRanking()?.no_op_candidate_id;
      if (noOpId) await selectCandidate(noOpId);
      showToast(t("品質評価を記録しました"), t("未接続EvaluatorはEVIDENCE INCOMPLETEとしてNO_OPへ安全側に倒しています。"), "success");
      setStatus(t("実験的Rankingとblind Human Reviewを作成しました。"), "success");
    } catch (error) {
      handleError(error, t("品質評価を開始できません"));
    } finally {
      setBusy(false);
    }
  }

  async function selectReviewCandidate(candidateId, index, eligible) {
    state.reviewMode = true;
    await selectCandidate(candidateId);
    if (eligible) state.reviewSelectionId = candidateId;
    renderProject();
    if (!eligible) {
      showToast(
        t(`Candidate ${blindLabel(index)} は試聴のみ可能です`),
        t("hard failureまたは評価証拠不足のため最終選択できません。"),
        "warning"
      );
    }
  }

  async function completeHumanReview() {
    const review = latestReview();
    if (!state.project || !review || !state.reviewSelectionId) return;
    setBusy(true);
    setStatus(t("Human Review結果を確定しています…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${state.project.project_id}/quality/reviews/${review.review_id}/complete`,
        {
          method: "POST",
          json: { selected_candidate_id: state.reviewSelectionId },
        }
      );
      applyProject(project);
      showToast(t("レビュー結果を採用しました"), t("選択とAdoptionを同じProject revisionへ記録しました。"), "success");
      setStatus(t("Human Reviewと最終選択を確定しました。"), "success");
    } catch (error) {
      handleError(error, t("Human Reviewを確定できません"));
    } finally {
      setBusy(false);
    }
  }

  async function runBurstNoiseBenchmark() {
    if (!state.project) return;
    setBusy(true);
    setStatus(t("BURST_NOISE model-free smokeを実行しています…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${state.project.project_id}/quality/benchmarks/burst-noise`,
        { method: "POST", json: {} }
      );
      applyProject(project);
      showToast(t("BURST_NOISE smokeを記録しました"), t("統計的妥当性は未校正です。"), "success");
      setStatus(t("Synthetic benchmark evidenceを追記しました。"), "success");
    } catch (error) {
      handleError(error, t("BURST_NOISE smokeを実行できません"));
    } finally {
      setBusy(false);
    }
  }

  async function moveHistory(direction) {
    if (!state.project || state.alignmentEditMode) return;
    if (direction === "undo" && cancelTransientRepairSelection()) return;
    stopPlayback(false);
    setBusy(true);
    setStatus(direction === "undo" ? t("元に戻しています…") : t("やり直しています…"), "busy");
    try {
      const project = await request(
        `${API}/projects/${state.project.project_id}/history/${direction}`,
        { method: "POST", body: new Uint8Array(0) }
      );
      state.waveforms.clear();
      state.candidateWaveforms.clear();
      applyProject(project);
      await loadProjectWaveforms();
      showToast(direction === "undo" ? t("元に戻しました") : t("やり直しました"), `Revision r${project.document_revision}`);
      setStatus(t("Project historyを移動しました。"), "success");
    } catch (error) {
      handleError(error, direction === "undo" ? t("元に戻せません") : t("やり直せません"));
    } finally {
      setBusy(false);
    }
  }

  async function exportFull() {
    if (!state.project) return;
    await downloadFromApi(
      `${API}/projects/${state.project.project_id}/export/full.wav`,
      `${safeDownloadName(state.project.name)}-repaired-full.wav`,
      t("Full WAVを書き出しました")
    );
  }

  async function exportSelection() {
    if (!state.project || !state.activeRepairId || !hasExportableRepairRegion()) return;
    const query = new URLSearchParams({ repair_id: state.activeRepairId });
    await downloadFromApi(
      `${API}/projects/${state.project.project_id}/export/region.wav?${query}`,
      `${safeDownloadName(state.project.name)}-repair-region.wav`,
      t("Repair Regionを書き出しました")
    );
  }

  async function downloadFromApi(url, filename, successMessage) {
    setBusy(true);
    setStatus(t("WAVを書き出しています…"), "busy");
    try {
      const blob = await request(url, { responseType: "blob" });
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 2_000);
      showToast(successMessage, filename);
      setStatus(t("WAV exportが完了しました。"), "success");
    } catch (error) {
      handleError(error, t("WAVを書き出せません"));
    } finally {
      setBusy(false);
    }
  }

  function monitorTrack(role) {
    const wasPlaying = state.playing;
    const sample = currentPlaybackSample();
    stopPlayback(false);
    state.monitorRole = role;
    state.auditionMode = role === "current_cover" ? "A" : "track";
    renderProject();
    if (wasPlaying) playFrom(sample);
  }

  function switchAudition(mode) {
    if (mode === "B" && !activeCandidate()) return;
    if (mode === "B" && state.volumeDraft?.candidateId === state.activeCandidateId && state.volumeDraft.gainDb !== 0) {
      previewCandidateVolume(state.volumeDraft.gainDb, state.playing);
      return;
    }
    const wasPlaying = state.playing;
    const previousMode = state.auditionMode;
    const sample = currentPlaybackSample();
    stopPlayback(false);
    state.auditionMode = mode;
    state.monitorRole = "current_cover";
    if (mode === "B") {
      const render = activeCandidate().render_span;
      state.playheadSample = (wasPlaying || ["B", "contextA", "contextB"].includes(previousMode))
        && sample >= render.start_sample && sample < render.end_sample ? sample : render.start_sample;
    }
    renderProject();
    if (wasPlaying) playFrom(mode === "B" ? state.playheadSample : sample);
  }

  function contextBindingMatchesProject(context, project) {
    return Boolean(context && project && context.projectId === project.project_id
      && context.revision === project.document_revision
      && context.head === project.history_state?.head_revision_id
      && (project.candidates || []).some((candidate) => candidate.candidate_id === context.candidateId));
  }

  function clearContextAudio() {
    if (state.auditionMode === "contextA" || state.auditionMode === "contextB") {
      stopPlayback(false);
      state.auditionMode = "A";
    }
    if (state.contextAudio) {
      if (state.contextAudio.aUrl) URL.revokeObjectURL(state.contextAudio.aUrl);
      if (state.contextAudio.bUrl) URL.revokeObjectURL(state.contextAudio.bUrl);
      state.contextAudio = null;
    }
  }

  async function activateContext(mode) {
    if (state.contextBusy) return;
    const conflictReason = mode === "b" ? candidateAdoptionConflictReason(state.activeCandidateId) : "";
    if (conflictReason) {
      setStatus(conflictReason, "idle");
      return;
    }
    if (mode === "b" && state.volumeDraft?.candidateId === state.activeCandidateId
        && (state.volumeDraft.gainDb !== 0 || (state.contextAudio?.volumeGainDb ?? 0) !== 0)) {
      await previewCandidateVolume(state.volumeDraft.gainDb, true);
      return;
    }
    const candidate = activeCandidate(), project = state.project;
    if (!candidate || !project) return;
    if (mode === "b" && (isCandidateRejected(candidate.candidate_id)
        || isCandidateAdopted(candidate.candidate_id)
        || (project.adoptions || []).some((item) => item.repair_id === candidate.repair_id)
        || activeCandidateQualitySummaries().length > 0)) return;
    const repair = (project.repairs || []).find((item) => item.repair_id === candidate.repair_id);
    if (!repair?.spans?.render_span) return;
    const binding = {projectId: project.project_id, candidateId: candidate.candidate_id,
      revision: project.document_revision, head: project.history_state?.head_revision_id};
    const render = repair.spans.render_span;
    const position = currentPlaybackSample();
    const sample = (state.playing || ["B", "contextA", "contextB"].includes(state.auditionMode))
      && position >= render.start_sample && position < render.end_sample
      ? position : render.start_sample;
    stopPlayback(false);
    let requestGeneration = state.playbackGeneration;
    state.contextBusy = true;
    updateControls();
    try {
      const current = await request(`${API}/projects/${binding.projectId}`);
      if (requestGeneration !== state.playbackGeneration) return;
      if (!contextBindingMatchesProject(binding, current)
          || !contextBindingMatchesProject(binding, state.project)
          || state.activeCandidateId !== binding.candidateId) {
        throw new ApiError(t("Projectが更新されました。再読込して試聴してください"), "STALE_CONTEXT", 409);
      }
      if (state.contextAudio && (!contextBindingMatchesProject(state.contextAudio, project)
          || state.contextAudio.candidateId !== candidate.candidate_id)) {
        clearContextAudio();
        requestGeneration = state.playbackGeneration;
      }
      const urlKey = mode === "a" ? "aUrl" : "bUrl";
      if (!state.contextAudio?.[urlKey]) {
        const query = new URLSearchParams({document_revision: String(binding.revision),
          head_revision_id: binding.head});
        const prefix = `${API}/projects/${binding.projectId}/candidates/${binding.candidateId}/context`;
        const audio = await request(`${prefix}/${mode}.wav?${query}`, {responseType: "blob"});
        const latest = await request(`${API}/projects/${binding.projectId}`);
        if (requestGeneration !== state.playbackGeneration) return;
        if (!contextBindingMatchesProject(binding, latest)
            || !contextBindingMatchesProject(binding, state.project)
            || state.activeCandidateId !== binding.candidateId) {
          throw new ApiError(t("Projectが更新されました。再読込して試聴してください"), "STALE_CONTEXT", 409);
        }
        if (!state.contextAudio) state.contextAudio = {...binding, render: {...repair.spans.render_span},
          aUrl: null, bUrl: null};
        state.contextAudio[urlKey] = URL.createObjectURL(audio);
      }
      state.auditionMode = mode === "a" ? "contextA" : "contextB";
      state.monitorRole = "current_cover";
      renderProject();
      await playFrom(sample);
    } catch (error) {
      if (requestGeneration !== state.playbackGeneration) return;
      clearContextAudio();
      const conflict = error.status === 409 && /Composite Repair Region/.test(error.message);
      handleError(error, conflict
        ? t("採用済みの修復とつなぎ範囲が重なっています。候補だけ聴くことはできます")
        : t("文脈付きの試聴を開始できません。状態が更新された場合はProjectを再読込してください"));
    } finally {
      state.contextBusy = false;
      renderCandidates();
      updateControls();
    }
  }

  async function playFrom(requestedSample) {
    const source = playableSource();
    if (!source || !state.project) return;
    stopPlayback(false);
    const generation = state.playbackGeneration;
    const controller = new AbortController();
    state.playbackAbort = controller;

    const range = playbackRange(source);
    if (!range || range.end_sample <= range.start_sample) return;
    if (source.kind === "track" && source.role === "original_vocal") {
      const guideId = state.project.tracks.original_vocal.canonical_artifact_id;
      const guideCount = state.project.artifacts[guideId].audio.sample_count;
      const guideSample = requestedSample + monitorAlignmentOffsetSamples();
      if (guideSample < 0 || guideSample >= guideCount) {
        setStatus(t("この位置には元ボーカルのGuide音声がありません。"), "idle");
        return;
      }
    }
    const sample = clamp(
      requestedSample >= range.start_sample && requestedSample < range.end_sample
        ? requestedSample
        : range.start_sample,
      range.start_sample,
      range.end_sample - 1
    );
    state.playbackStartSample = sample;
    $("overlayAudio").pause();
    const audio = new Audio(source.url);
    audio.preload = "auto";
    state.audio = audio;
    state.playbackEndSample = range.end_sample;
    const isCurrent = () => generation === state.playbackGeneration && state.audio === audio;

    try {
      await waitForAudioMetadata(audio, controller.signal);
      if (!isCurrent()) return;
      audio.currentTime = Math.max(0, projectSampleToAudioSeconds(sample, source));
      await waitForAudioSeek(audio, controller.signal);
      if (!isCurrent()) return;
      await audio.play();
      if (!isCurrent()) { audio.pause(); return; }
      state.playing = true;
      state.playheadSample = sample;
      updateControls();
      updatePlaybackFrame();
      setStatus(t(`${auditionLabel()}を再生中`), "success");
    } catch (error) {
      if (!isCurrent()) return;
      state.audio = null;
      state.playbackAbort = null;
      state.playing = false;
      handleError(error, t("音声を再生できません"));
      updateControls();
    }
  }

  function stopPlayback(resetToStart) {
    const source = resetToStart ? playableSource() : null;
    const range = source ? playbackRange(source) : null;
    // Playback progress must not overwrite the user's audition start point.
    const resetSample = range
      ? Number.isSafeInteger(state.playbackStartSample)
        && state.playbackStartSample >= range.start_sample && state.playbackStartSample < range.end_sample
        ? state.playbackStartSample : range.start_sample
      : state.selection?.start_sample;
    ++state.playbackGeneration;
    state.playbackAbort?.abort();
    state.playbackAbort = null;
    if (state.animationFrame) cancelAnimationFrame(state.animationFrame);
    state.animationFrame = 0;
    if (state.audio) {
      state.audio.pause();
      state.audio.removeAttribute("src");
      state.audio.load();
    }
    state.audio = null;
    const wasPlaying = state.playing;
    state.playing = false;
    if (resetToStart) {
      state.playheadSample = resetSample ?? 0;
      followPlaybackInView();
    }
    if (wasPlaying) setStatus(t("再生を停止しました。"), "idle");
    updateControls();
    updateTimeReadout();
    drawPlayhead();
  }

  function updatePlaybackFrame() {
    if (!state.playing || !state.audio) return;
    const source = playableSource();
    if (!source) return stopPlayback(false);
    const range = playbackRange(source);
    if (!range) return stopPlayback(false);
    const sample = audioSecondsToProjectSample(state.audio.currentTime, source);
    state.playheadSample = clamp(sample, range.start_sample, range.end_sample);
    followPlaybackInView();
    updateTimeReadout();
    drawPlayhead();
    if (state.playheadSample >= state.playbackEndSample || state.audio.ended) {
      stopPlayback(true);
      return;
    }
    state.animationFrame = requestAnimationFrame(updatePlaybackFrame);
  }

  function playableSource() {
    if (!state.project) return null;
    if (state.auditionMode === "contextA" || state.auditionMode === "contextB") {
      const context = state.contextAudio;
      if (!contextBindingMatchesProject(context, state.project)
          || context.candidateId !== state.activeCandidateId) return null;
      return {kind: "context", url: state.auditionMode === "contextA" ? context.aUrl : context.bUrl,
        render: context.render};
    }
    if (state.auditionMode === "B") {
      const candidate = activeCandidate();
      if (!candidate) return null;
      return {
        kind: "candidate",
        candidate,
        url: `${API}/projects/${state.project.project_id}/candidates/${candidate.candidate_id}/audio`,
      };
    }
    const role = state.auditionMode === "track" ? state.monitorRole : "current_cover";
    if (!state.project.tracks?.[role]) return null;
    return {
      kind: "track",
      role,
      url: `${API}/projects/${state.project.project_id}/audio/${role}`,
    };
  }

  function playbackRange(source) {
    const total = timelineSampleCount();
    if (source.kind === "context") return {...source.render};
    if (source.kind === "candidate") {
      const render = source.candidate.render_span;
      return render ? { ...render } : null;
    }
    const range = state.selection ? { ...state.selection } : { start_sample: 0, end_sample: total };
    if (source.kind === "track" && source.role === "original_vocal") {
      const offset = monitorAlignmentOffsetSamples();
      const artifactId = state.project?.tracks?.original_vocal?.canonical_artifact_id;
      const guideCount = state.project?.artifacts?.[artifactId]?.audio?.sample_count;
      if (!Number.isSafeInteger(guideCount)) return null;
      range.start_sample = Math.max(range.start_sample, 0, -offset);
      range.end_sample = Math.min(range.end_sample, total, guideCount - offset);
    }
    return range.end_sample > range.start_sample ? range : null;
  }

  function projectSampleToAudioSeconds(sample, source) {
    const rate = state.project.canonical_sample_rate;
    if (source.kind === "candidate") return (sample - source.candidate.render_span.start_sample) / rate;
    if (source.kind === "track" && source.role === "original_vocal")
      return (sample + monitorAlignmentOffsetSamples()) / rate;
    return sample / rate;
  }

  function audioSecondsToProjectSample(seconds, source) {
    const rate = state.project.canonical_sample_rate;
    const localSamples = Math.round(seconds * rate);
    return source.kind === "candidate"
      ? source.candidate.render_span.start_sample + localSamples
      : source.kind === "track" && source.role === "original_vocal"
        ? localSamples - monitorAlignmentOffsetSamples()
      : localSamples;
  }

  function currentPlaybackSample() {
    if (!state.playing || !state.audio) return state.playheadSample;
    const source = playableSource();
    return source ? audioSecondsToProjectSample(state.audio.currentTime, source) : state.playheadSample;
  }

  function waitForAudioMetadata(audio, signal) {
    if (audio.readyState >= 1) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const loaded = () => { cleanup(); resolve(); };
      const failed = () => { cleanup(); reject(new Error(t("audio metadataを読み込めません"))); };
      const aborted = () => { cleanup(); reject(new Error(t("audio loadを中断しました"))); };
      const cleanup = () => {
        audio.removeEventListener("loadedmetadata", loaded);
        audio.removeEventListener("error", failed);
        signal.removeEventListener("abort", aborted);
      };
      audio.addEventListener("loadedmetadata", loaded, { once: true });
      audio.addEventListener("error", failed, { once: true });
      signal.addEventListener("abort", aborted, { once: true });
      audio.load();
    });
  }

  function waitForAudioSeek(audio, signal) {
    if (!audio.seeking) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const settled = () => { cleanup(); resolve(); };
      const failed = () => { cleanup(); reject(new Error(t("audio seekを完了できません"))); };
      const aborted = () => { cleanup(); reject(new Error(t("audio seekを中断しました"))); };
      const cleanup = () => {
        audio.removeEventListener("seeked", settled);
        audio.removeEventListener("error", failed);
        signal.removeEventListener("abort", aborted);
      };
      audio.addEventListener("seeked", settled, { once: true });
      audio.addEventListener("error", failed, { once: true });
      signal.addEventListener("abort", aborted, { once: true });
    });
  }

  function timelineCanvasWidth() {
    return Math.max(1, elements.canvases?.get("current_cover")?.getBoundingClientRect().width || 1000);
  }

  function maximumTimelineZoom() {
    const total = timelineSampleCount();
    return total ? Math.max(1, Math.min(total, Math.max(16, total / timelineCanvasWidth()))) : 1;
  }

  function zoomSliderValue(zoom) {
    const maximum = maximumTimelineZoom();
    return maximum > 1 ? Math.log(zoom) / Math.log(maximum) : 0;
  }

  function anchoredZoomStart(sample, x, width, length, total) {
    const maxStart = Math.max(0, total - length);
    if (!maxStart) return 0;
    const interiorWidth = timelineCanvasGeometry(width, 1, 1 + length).audioWidth;
    const interior = Math.round(sample - x / interiorWidth * length);
    const candidates = [0, maxStart];
    if (maxStart > 1) candidates.push(clamp(interior, 1, maxStart - 1));
    return candidates.reduce((best, start) => {
      const { before, audioWidth } = timelineCanvasGeometry(width, start, start + length);
      const projectedX = before + (sample - start) / length * audioWidth;
      const error = Math.abs(projectedX - x);
      return error < best.error ? { start, error } : best;
    }, { start: 0, error: Infinity }).start;
  }

  function zoomAround(requestedZoom, anchorSample, anchorX, width = timelineCanvasWidth()) {
    const total = timelineSampleCount();
    if (!total || !Number.isFinite(requestedZoom)) return;
    const zoom = clamp(requestedZoom, 1, maximumTimelineZoom());
    if (Math.abs(zoom - state.view.zoom) < 1e-9) return;
    const length = Math.max(1, Math.ceil(total / zoom));
    const sample = clamp(Math.round(anchorSample), 0, total);
    const x = clamp(anchorX, 0, width);
    state.view.zoom = zoom;
    state.view.startSample = anchoredZoomStart(sample, x, width, length, total);
    updateViewBounds();
    drawAll();
    debounceWaveformRefresh();
  }

  function changeZoom() {
    const width = timelineCanvasWidth();
    const center = state.view.startSample + Math.round((state.view.endSample - state.view.startSample) / 2);
    zoomAround(Math.pow(maximumTimelineZoom(), clamp(Number(elements.zoomRange.value), 0, 1)),
      center, sampleToX(center, width), width);
  }

  function zoomByStep(factor) {
    const width = timelineCanvasWidth();
    const visible = (sample) => Number.isSafeInteger(sample)
      && sample >= state.view.startSample && sample <= state.view.endSample;
    const selectionCenter = state.selection
      ? Math.round((state.selection.start_sample + state.selection.end_sample) / 2) : null;
    const anchor = visible(state.playheadSample) ? state.playheadSample
      : visible(selectionCenter) ? selectionCenter
        : state.view.startSample + Math.round((state.view.endSample - state.view.startSample) / 2);
    zoomAround(state.view.zoom * factor, anchor, sampleToX(anchor, width), width);
  }

  function zoomFromWheel(event) {
    if (!event.ctrlKey || !timelineSampleCount() || !Number.isFinite(event.deltaY) || !event.deltaY) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    event.preventDefault();
    const x = clamp(event.clientX - rect.left, 0, rect.width);
    const sample = Math.round(projectSampleFromX(x, rect.width));
    const unit = event.deltaMode === 1 ? 3 : event.deltaMode === 2 ? 1 : 100;
    const factor = Math.pow(1.5, -clamp(event.deltaY / unit, -3, 3));
    zoomAround(state.view.zoom * factor, sample, x, rect.width);
  }

  function changeTimelineScroll() {
    const total = timelineSampleCount();
    const length = Math.max(1, state.view.endSample - state.view.startSample);
    const maxStart = Math.max(0, total - length);
    state.view.startSample = Math.round((Number(elements.timelineScroll.value) / 1000) * maxStart);
    updateViewBounds();
    drawAll();
  }

  function fitSelection() {
    if (!state.selection || state.alignmentEditMode || state.drag) return;
    const total = timelineSampleCount();
    const { start_sample: start, end_sample: end } = state.selection;
    if (start < 0 || end <= start || end > total) return;
    // Leave a quarter of the selection on each side for context where possible.
    state.view.zoom = clamp(total / ((end - start) * 1.5), 1, maximumTimelineZoom());
    const length = Math.ceil(total / state.view.zoom);
    state.view.startSample = Math.round((start + end - length) / 2);
    updateViewBounds();
    drawAll();
    debounceWaveformRefresh();
  }

  function fitTimeline() {
    state.view.zoom = 1;
    state.view.startSample = 0;
    elements.zoomRange.value = "0";
    updateViewBounds();
    drawAll();
    debounceWaveformRefresh();
  }

  let waveformRefreshTimer = 0;
  function debounceWaveformRefresh() {
    clearTimeout(waveformRefreshTimer);
    waveformRefreshTimer = setTimeout(() => loadProjectWaveforms(), 220);
  }

  function updateViewBounds() {
    const total = timelineSampleCount();
    const zoom = clamp(state.view.zoom || 1, 1, maximumTimelineZoom());
    const length = total ? Math.max(1, Math.ceil(total / zoom)) : 0;
    const maxStart = Math.max(0, total - length);
    state.view.zoom = zoom;
    state.view.startSample = clamp(state.view.startSample || 0, 0, maxStart);
    state.view.endSample = Math.min(total, state.view.startSample + length);
    elements.zoomRange.value = String(zoomSliderValue(zoom));
    elements.zoomOutput.textContent = `${zoom.toFixed(1).replace(/\.0$/, "")}×`;
    if (elements.zoomInButton) elements.zoomInButton.disabled = !total || zoom >= maximumTimelineZoom() - 1e-9;
    if (elements.zoomOutButton) elements.zoomOutButton.disabled = !total || zoom <= 1 + 1e-9;
    elements.timelineScroll.disabled = maxStart === 0;
    elements.timelineScroll.value = maxStart
      ? String(Math.round((state.view.startSample / maxStart) * 1000))
      : "0";
    elements.viewStartLabel.textContent = formatShortTime(state.view.startSample);
    elements.viewEndLabel.textContent = formatShortTime(state.view.endSample);
  }

  function followPlaybackInView() {
    // Paging during a gesture would change the pointer-to-sample mapping.
    if (state.drag || state.alignmentDrag) return;
    const total = timelineSampleCount();
    const length = state.view.endSample - state.view.startSample;
    if (!total || length <= 0 || length >= total) return;
    const sample = clamp(state.playheadSample, 0, total - 1);
    if (sample >= state.view.startSample && sample < state.view.endSample) return;
    const start = sample < state.view.startSample ? sample
      : state.view.startSample + Math.floor((sample - state.view.startSample) / length) * length;
    const nextStart = clamp(start, 0, total - length);
    if (nextStart === state.view.startSample) return;
    state.view.startSample = nextStart;
    updateViewBounds();
    // Peaks cover the whole track: paging needs a redraw, not a new audio fetch.
    drawAll();
  }

  function revealSpan(span) {
    const total = timelineSampleCount();
    if (!span || !total) return;
    const viewLength = Math.max(1, state.view.endSample - state.view.startSample);
    if (span.start_sample >= state.view.startSample && span.end_sample <= state.view.endSample) return;
    state.view.startSample = clamp(
      Math.round((span.start_sample + span.end_sample - viewLength) / 2),
      0,
      Math.max(0, total - viewLength)
    );
    updateViewBounds();
  }

  function drawAll() {
    drawRuler();
    for (const { role } of TRACKS) drawWaveform(role);
    drawCandidatePreview();
    drawPlayhead();
  }

  function prepareCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    const ratio = Math.max(1, window.devicePixelRatio || 1);
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    return { context, width, height };
  }

  function drawWaveform(role) {
    const canvas = elements.canvases.get(role);
    if (!canvas) return;
    const { context, width, height } = prepareCanvas(canvas);
    const waveform = state.waveforms.get(role);
    drawTrackGrid(context, width, height);
    drawTimelineGutters(context, width, height);
    drawSpanOverlays(context, width, height);

    if (!waveform?.peaks?.length || state.view.endSample <= state.view.startSample) {
      context.strokeStyle = "rgba(255,255,255,.06)";
      context.beginPath();
      context.moveTo(0, Math.round(height / 2) + 0.5);
      context.lineTo(width, Math.round(height / 2) + 0.5);
      context.stroke();
      drawRepairMarkers(context, width);
      drawProjectBoundaries(context, width, height);
      return;
    }

    const track = TRACKS.find((item) => item.role === role);
    const center = height / 2;
    const amplitude = height * 0.39;
    const guideOffset = role === "original_vocal" && !state.alignmentEditMode ? committedAlignmentOffset() : 0;
    const coverShift = role === "current_cover" && state.alignmentEditMode
      ? visualAlignmentOffsetSamples() : 0;
    const clipStart = role === "original_vocal" ? -guideOffset : coverShift;
    drawClipExtent(context, width, height, clipStart, clipStart + waveform.sampleCount, role);
    if (role === "original_vocal") {
      const coveredStart = Math.max(state.view.startSample, -guideOffset);
      const coveredEnd = Math.min(state.view.endSample, waveform.sampleCount - guideOffset);
      context.fillStyle = "rgba(171, 147, 255, .055)";
      if (coveredStart > state.view.startSample) context.fillRect(0, 0, sampleToX(coveredStart, width), height);
      if (coveredEnd < state.view.endSample) context.fillRect(
        sampleToX(Math.max(coveredEnd, state.view.startSample), width), 0,
        width - sampleToX(Math.max(coveredEnd, state.view.startSample), width), height);
    }
    context.strokeStyle = track.color;
    context.globalAlpha = role === "current_cover" ? 0.88 : 0.72;
    context.lineWidth = 1;
    context.beginPath();
    // A zoomed-out pixel can cover several cached buckets. Keep both extrema,
    // including narrow transients between adjacent pixel positions.
    const peaks = waveform.peaks;
    const bucketsPerSample = peaks.length / waveform.sampleCount;
    const samplesPerPixel = (projectSampleFromX(width, width) - projectSampleFromX(0, width)) / width;
    for (let x = 0; x < width; x += 1) {
      const projectSample = projectSampleFromX(x, width);
      const sample = projectSample + guideOffset - coverShift;
      const left = sample * bucketsPerSample;
      const right = (sample + samplesPerPixel) * bucketsPerSample;
      if (right <= 0 || left >= peaks.length) continue;
      const first = Math.max(0, Math.floor(left));
      const limit = Math.min(peaks.length, Math.ceil(right));
      let [minimum, maximum] = peaks[first];
      for (let index = first + 1; index < limit; index += 1) {
        minimum = Math.min(minimum, peaks[index][0]);
        maximum = Math.max(maximum, peaks[index][1]);
      }
      const top = center - maximum * amplitude;
      const bottom = center - minimum * amplitude;
      context.moveTo(x + 0.5, top);
      context.lineTo(x + 0.5, maximum === minimum && maximum !== 0 ? top + 1 : bottom);
    }
    context.stroke();
    context.globalAlpha = 1;

    context.strokeStyle = "rgba(223,239,235,.08)";
    context.beginPath();
    context.moveTo(0, Math.round(center) + 0.5);
    context.lineTo(width, Math.round(center) + 0.5);
    context.stroke();
    drawRepairMarkers(context, width);
    drawProjectBoundaries(context, width, height);
  }

  function drawTimelineGutters(context, width, height) {
    const { before, after } = timelineCanvasGeometry(width);
    context.fillStyle = "rgba(3, 8, 12, .55)";
    if (before) context.fillRect(0, 0, before, height);
    if (after) context.fillRect(width - after, 0, after, height);
  }

  function drawClipExtent(context, width, height, start, end, role) {
    const left = sampleToX(start, width);
    const right = sampleToX(end, width);
    if (right <= 0 || left >= width) return;
    context.fillStyle = role === "current_cover" ? "rgba(171, 147, 255, .035)" : "rgba(113, 231, 197, .025)";
    context.fillRect(Math.max(0, left), 0, Math.min(width, right) - Math.max(0, left), height);
    context.strokeStyle = role === "current_cover" ? "rgba(171, 147, 255, .8)" : "rgba(113, 231, 197, .55)";
    context.lineWidth = 1;
    for (const x of [left, right]) {
      if (x < 0 || x > width) continue;
      context.beginPath();
      context.moveTo(Math.round(x) + 0.5, 0);
      context.lineTo(Math.round(x) + 0.5, height);
      context.stroke();
    }
  }

  function drawProjectBoundaries(context, width, height, ruler = false) {
    const total = timelineSampleCount();
    if (!total) return;
    for (const [boundary, label] of [[0, "0:00.000"], [total, `END ${formatClock(total / state.project.canonical_sample_rate)}`]]) {
      if (boundary < state.view.startSample || boundary > state.view.endSample) continue;
      const x = sampleToX(boundary, width);
      const zeroSnap = boundary === 0 && state.alignmentEditMode && visualAlignmentOffsetSamples() === 0;
      context.strokeStyle = zeroSnap ? "rgba(242, 189, 105, .96)" : "rgba(242, 189, 105, .48)";
      context.lineWidth = zeroSnap ? 2 : 1;
      context.beginPath();
      context.moveTo(Math.round(x) + 0.5, 0);
      context.lineTo(Math.round(x) + 0.5, height);
      context.stroke();
      if (ruler) {
        context.fillStyle = zeroSnap ? "rgba(242, 189, 105, .96)" : "rgba(242, 189, 105, .78)";
        context.font = "11px 'Cascadia Code', Consolas, monospace";
        context.textAlign = boundary === 0 ? "left" : "right";
        context.fillText(label, boundary === 0 ? x + 4 : x - 4, 5);
      }
    }
    context.textAlign = "left";
    context.lineWidth = 1;
  }

  function drawTrackGrid(context, width, height) {
    context.fillStyle = "rgba(8,13,18,.12)";
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "rgba(219,235,246,.075)";
    context.lineWidth = 1;
    for (const { x } of timelineTicks(width)) {
      context.beginPath();
      context.moveTo(x, 0);
      context.lineTo(x, height);
      context.stroke();
    }
  }

  function drawSpanOverlays(context, width, height) {
    const spans = computedSpans();
    if (!spans) return;
    const layers = [
      { span: spans.render_span, fill: "rgba(242,189,105,.075)", stroke: "rgba(242,189,105,.42)" },
      { span: spans.blend_span, fill: "rgba(113,231,197,.085)", stroke: "rgba(113,231,197,.5)" },
      { span: spans.semantic_span, fill: "rgba(171,147,255,.13)", stroke: "rgba(171,147,255,.82)" },
    ];
    for (const layer of layers) {
      const bounds = spanPixelBounds(layer.span, width);
      if (!bounds) continue;
      context.fillStyle = layer.fill;
      context.fillRect(bounds.start, 0, Math.max(1, bounds.end - bounds.start), height);
      context.strokeStyle = layer.stroke;
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(Math.round(bounds.start) + 0.5, 0);
      context.lineTo(Math.round(bounds.start) + 0.5, height);
      context.moveTo(Math.round(bounds.end) - 0.5, 0);
      context.lineTo(Math.round(bounds.end) - 0.5, height);
      context.stroke();
    }
  }

  function drawRepairMarkers(context, width) {
    const numbers = activeRepairNumbers();
    for (const repair of state.project?.repairs || []) {
      if (!numbers.has(repair.repair_id)) continue;
      const span = repair.spans?.blend_span;
      const bounds = spanPixelBounds(span, width);
      if (!bounds) continue;
      const selected = repair.repair_id === state.activeRepairId;
      context.fillStyle = selected ? "rgba(171,147,255,.95)" : "rgba(171,147,255,.42)";
      context.fillRect(bounds.start, 2, Math.max(2, bounds.end - bounds.start), selected ? 4 : 2);
      context.fillStyle = selected ? "#dccfff" : "#ab93ff";
      context.font = "bold 10px sans-serif";
      context.fillText(`#${numbers.get(repair.repair_id)}`, bounds.start + 2, 17);
    }
  }

  function timelineTicks(width) {
    const rate = state.project?.canonical_sample_rate || 48_000;
    const { startSample: start, endSample: end } = state.view;
    if (end <= start) return [];
    const { audioWidth } = timelineCanvasGeometry(width);
    const step = niceInterval((end - start) / rate * 90 / audioWidth);
    const ticks = [];
    for (let i = Math.ceil(start / (step * rate)); i * step * rate < end; i++) {
      const sample = Math.round(i * step * rate);
      if (sample <= start || sample >= end) continue;
      const x = sampleToX(sample, width);
      ticks.push({ x: Math.round(x) + 0.5, seconds: i * step, step });
    }
    return ticks;
  }

  function drawRuler() {
    const { context, width, height } = prepareCanvas(elements.rulerCanvas);
    if (state.view.endSample <= state.view.startSample) return;
    drawTimelineGutters(context, width, height);
    context.strokeStyle = "rgba(255,255,255,.26)";
    context.fillStyle = "#a7b5c1";
    context.font = "11px 'Cascadia Code', Consolas, monospace";
    context.textBaseline = "top";
    const { before, after } = timelineCanvasGeometry(width);
    const labelEnd = after ? width - after - 96 : width;
    for (const { x, seconds, step } of timelineTicks(width)) {
      context.beginPath();
      context.moveTo(x, height - 8);
      context.lineTo(x, height);
      context.stroke();
      const label = formatRulerTime(seconds, step);
      if ((!before || x > before + 60) && x + 4 + context.measureText(label).width < labelEnd) {
        context.fillText(label, x + 4, 5);
      }
    }
    drawProjectBoundaries(context, width, height, true);
  }

  function drawCandidatePreview() {
    const canvas = elements.candidatePreviewCanvas;
    const { context, width, height } = prepareCanvas(canvas);
    const candidate = activeCandidate();
    const waveform = candidate ? state.candidateWaveforms.get(candidate.candidate_id) : null;
    context.strokeStyle = "rgba(113,231,197,.12)";
    context.beginPath();
    context.moveTo(0, Math.round(height / 2) + 0.5);
    context.lineTo(width, Math.round(height / 2) + 0.5);
    context.stroke();
    if (!waveform?.peaks?.length) return;
    const center = height / 2;
    const amplitude = height * 0.39;
    context.strokeStyle = "rgba(113,231,197,.86)";
    context.lineWidth = 1;
    context.beginPath();
    for (let x = 0; x < width; x += 1) {
      const index = clamp(Math.floor((x / Math.max(1, width - 1)) * waveform.peaks.length), 0, waveform.peaks.length - 1);
      const [minimum, maximum] = waveform.peaks[index];
      context.moveTo(x + 0.5, center - maximum * amplitude);
      context.lineTo(x + 0.5, center - minimum * amplitude);
    }
    context.stroke();
  }

  function drawPlayhead() {
    const total = timelineSampleCount();
    const visible = total > 0
      && state.playheadSample >= state.view.startSample
      && state.playheadSample <= state.view.endSample;
    elements.playhead.classList.toggle("is-visible", visible);
    if (!visible) return;
    const firstCanvas = elements.canvases.get("current_cover");
    const width = firstCanvas?.getBoundingClientRect().width || 0;
    const x = sampleToX(state.playheadSample, width);
    elements.playhead.style.left = `calc(var(--track-label-width) + ${Math.round(x)}px)`;
  }

  function spanPixelBounds(span, width) {
    if (!span || span.end_sample <= state.view.startSample || span.start_sample >= state.view.endSample) return null;
    return {
      start: sampleToX(Math.max(span.start_sample, state.view.startSample), width),
      end: sampleToX(Math.min(span.end_sample, state.view.endSample), width),
    };
  }

  function sampleToX(sample, width) {
    const length = Math.max(1, state.view.endSample - state.view.startSample);
    const { before, audioWidth } = timelineCanvasGeometry(width);
    return before + ((sample - state.view.startSample) / length) * audioWidth;
  }

  function sampleFromPointer(event, canvas) {
    const rect = canvas.getBoundingClientRect();
    const sample = Math.round(projectSampleFromX(event.clientX - rect.left, rect.width));
    return clamp(sample, 0, timelineSampleCount());
  }

  function timelineCanvasGeometry(width, startSample = state.view.startSample, endSample = state.view.endSample) {
    const total = timelineSampleCount();
    const canvasWidth = Math.max(1, Math.round(width)); // same CSS-pixel grid as prepareCanvas()
    const edge = Math.min(36, Math.floor(canvasWidth / 8));
    const before = total && startSample === 0 ? edge : 0;
    const after = total && endSample === total ? edge : 0;
    return { before, after, audioWidth: Math.max(1, canvasWidth - before - after) };
  }

  function projectSampleFromX(x, width) {
    const { before, audioWidth } = timelineCanvasGeometry(width);
    return state.view.startSample + (x - before) / audioWidth
      * (state.view.endSample - state.view.startSample);
  }

  function pointerInProjectAudio(event, canvas) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const { before, after } = timelineCanvasGeometry(rect.width);
    return x >= before && x <= Math.round(rect.width) - after;
  }

  async function decodeAudioPeaks(arrayBuffer, pointCount) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error(t("Web Audio APIを利用できません"));
    state.audioContext ||= new AudioContextClass();
    const audioBuffer = await state.audioContext.decodeAudioData(arrayBuffer.slice(0));
    const data = audioBuffer.getChannelData(0);
    const points = Math.max(1, Math.min(pointCount, data.length));
    const peaks = [];
    for (let point = 0; point < points; point += 1) {
      const start = Math.floor((point * data.length) / points);
      const end = Math.max(start + 1, Math.floor(((point + 1) * data.length) / points));
      let minimum = 1;
      let maximum = -1;
      for (let index = start; index < end; index += 1) {
        const value = data[index] || 0;
        if (value < minimum) minimum = value;
        if (value > maximum) maximum = value;
      }
      peaks.push([minimum, maximum]);
    }
    return {
      sampleRate: audioBuffer.sampleRate,
      sampleCount: audioBuffer.length,
      peaks,
    };
  }

  function normalizePeaks(value) {
    if (!Array.isArray(value)) return [];
    return value.map((point) => {
      if (Array.isArray(point)) return [finiteAmplitude(point[0]), finiteAmplitude(point[1])];
      const amplitude = Math.abs(finiteAmplitude(point));
      return [-amplitude, amplitude];
    });
  }

  function finiteAmplitude(value) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? clamp(numeric, -1, 1) : 0;
  }

  function activeRepair() {
    return (state.project?.repairs || []).find((repair) => repair.repair_id === state.activeRepairId) || null;
  }

  function activeRepairCandidates() {
    if (!state.activeRepairId) return [];
    return (state.project?.candidates || []).filter((candidate) => candidate.repair_id === state.activeRepairId);
  }

  function qualityProjection() {
    return state.project?.quality_state || null;
  }

  function activeQualityState() {
    if (!state.activeRepairId) return null;
    const projection = qualityProjection();
    if (!projection) return null;
    const workflow = (projection.repair_workflows || []).find(
      (item) => item.repair_id === state.activeRepairId
    ) || null;
    return {
      summaries: (projection.candidate_summaries || []).filter(
        (item) => item.repair_id === state.activeRepairId
      ),
      ranking: workflow?.latest_ranking || (projection.latest_ranking?.repair_id === state.activeRepairId
        ? projection.latest_ranking
        : null),
      review: workflow?.latest_review || (projection.latest_review?.repair_id === state.activeRepairId
        ? projection.latest_review
        : null),
      decision: workflow?.latest_decision || (projection.latest_decision?.repair_id === state.activeRepairId
        ? projection.latest_decision
        : null),
    };
  }

  function activeCandidateQualitySummaries() {
    return activeQualityState()?.summaries || [];
  }

  function candidateQualitySummary(candidateId) {
    return activeCandidateQualitySummaries().find(
      (item) => item.candidate_id === candidateId
    ) || null;
  }

  function latestRanking() {
    return activeQualityState()?.ranking || null;
  }

  function latestReview() {
    return activeQualityState()?.review || null;
  }

  function latestDecision() {
    return activeQualityState()?.decision || null;
  }

  function evaluatorInventory() {
    return qualityProjection()?.evaluator_inventory || [];
  }

  function benchmarkRuns() {
    return qualityProjection()?.benchmark_runs || [];
  }

  function rankingCandidates(ranking) {
    return Array.isArray(ranking?.candidates) ? ranking.candidates : [];
  }

  function candidateSelectionEligible(candidateId) {
    if (isCandidateRejected(candidateId)) return false;
    const summaries = activeCandidateQualitySummaries();
    if (!summaries.length) return true;
    const summary = summaries.find((item) => item.candidate_id === candidateId);
    return Boolean(summary?.selection_eligible);
  }

  function candidateById(candidateId) {
    return (state.project?.candidates || []).find(
      (candidate) => candidate.candidate_id === candidateId
    ) || null;
  }

  function candidateDisplayInfo(candidate, index) {
    const producerKind = candidate?.producer?.kind || "unknown";
    const isNoOp = producerKind === "no_op";
    const titles = {
      no_op: t("元の歌唱を保持"),
      manual_import: `Manual Candidate ${index + 1}`,
      adapter_generated: `Generated Candidate ${index + 1}`,
      delta_generated: `Delta Candidate ${index + 1}`,
    };
    const methods = {
      no_op: "NO_OP · zero delta",
      manual_import: "Manual WAV import",
      adapter_generated: "Adapter generated",
      delta_generated: "Guide/Lead delta",
    };
    const summary = candidateQualitySummary(candidate.candidate_id);
    const badges = [];
    if (isCandidateRejected(candidate.candidate_id)) badges.push({ label: "Rejected", tone: "fail" });
    const digest = state.project?.artifacts?.[candidate.artifact_id]?.blob_sha256;
    if (digest && activeRepairCandidates().slice(0, index).some(
      (other) => state.project?.artifacts?.[other.artifact_id]?.blob_sha256 === digest)) {
      badges.push({ label: t("同一音声"), tone: "neutral" });
    }
    if (summary) {
      const status = String(summary.quality_status || "NOT_RANKED").toUpperCase();
      const tone = status === "ELIGIBLE"
        ? "pass"
        : status === "HARD_REJECTED"
          ? "fail"
          : status === "EVIDENCE_INCOMPLETE"
            ? "incomplete"
            : "neutral";
      badges.push({ label: status.replaceAll("_", " "), tone });
      badges.push({
        label: `Locality ${summary.locality_status || "UNKNOWN"}`,
        tone: summary.locality_status === "PASS" ? "pass" : "fail",
      });
      const evidence = Array.isArray(summary.evaluator_evidence) ? summary.evaluator_evidence : [];
      const measured = evidence.filter((item) => String(item.status).toUpperCase() === "MEASURED").length;
      const notEvaluated = evidence.filter((item) => String(item.status).toUpperCase() === "NOT_EVALUATED").length;
      if (measured) badges.push({ label: `Measured ${measured} · UNCALIBRATED`, tone: "incomplete" });
      if (notEvaluated) badges.push({ label: `NOT_EVALUATED ${notEvaluated}`, tone: "neutral" });
    } else {
      badges.push({ label: t("未評価"), tone: "neutral" });
    }
    if (isNoOp) badges.unshift({ label: "NO_OP", tone: "no-op" });
    const volume = candidate?.producer?.volume_match;
    return {
      title: volume ? t(`音量調整 Candidate ${index + 1}`) : (titles[producerKind] || `Candidate ${index + 1}`),
      method: volume ? t(`音量調整済み · ${volume.gain_db >= 0 ? "+" : ""}${volume.gain_db.toFixed(1)} dB`)
        : (methods[producerKind] || producerKind),
      badges,
      isNoOp,
    };
  }

  function makeQualityBadge(label, tone = "neutral") {
    const badge = document.createElement("span");
    badge.className = `quality-badge is-${tone}`;
    badge.textContent = label;
    return badge;
  }

  function evaluatorStatus(item) {
    return String(item?.status || "UNAVAILABLE").toUpperCase();
  }

  function reviewCandidateOrder(review) {
    return Array.isArray(review?.candidate_order) ? review.candidate_order : [];
  }

  function blindLabel(index) {
    const review = latestReview();
    const candidateId = reviewCandidateOrder(review)[index];
    return review?.blind_labels?.[candidateId] || String.fromCharCode(65 + index);
  }

  function renderAuditionLabels() {
    elements.auditionALabel.textContent = "Current Cover";
    const candidate = activeCandidate();
    if (!candidate) {
      elements.auditionBLabel.textContent = t("Candidate未選択");
      return;
    }
    const review = latestReview();
    const reviewIndex = reviewCandidateOrder(review).indexOf(candidate.candidate_id);
    elements.auditionBLabel.textContent = state.reviewMode && reviewIndex >= 0
      ? `Blind ${blindLabel(reviewIndex)}`
      : candidateDisplayInfo(candidate, Math.max(0, activeRepairCandidates().findIndex(
        (item) => item.candidate_id === candidate.candidate_id))).title;
  }

  function activeCandidate() {
    return (state.project?.candidates || []).find((candidate) => candidate.candidate_id === state.activeCandidateId) || null;
  }

  function isCandidateAdopted(candidateId) {
    return (state.project?.adoptions || []).some((adoption) => adoption.candidate_id === candidateId);
  }

  function isCandidateRejected(candidateId) {
    return (state.project?.candidate_rejections || []).some(
      (rejection) => rejection.candidate_id === candidateId);
  }

  function hasExportableRepairRegion() {
    if (!state.activeRepairId) return false;
    const region = (state.project?.composite_repair_regions || []).find((item) =>
      (item.repair_ids || []).includes(state.activeRepairId)
    );
    if (!region) return false;
    const memberIds = new Set(region.repair_ids || []);
    return (state.project?.adoptions || []).some((adoption) => memberIds.has(adoption.repair_id));
  }

  function timelineSampleCount() {
    return Number(state.project?.timeline?.end_sample) || 0;
  }

  function orderedSpan(first, second) {
    const start = Math.min(first, second);
    const end = Math.max(first, second);
    return { start_sample: start, end_sample: Math.max(start + 1, end) };
  }

  function spanLength(span) {
    return span ? Math.max(0, span.end_sample - span.start_sample) : 0;
  }

  function copySpans(spans) {
    return {
      semantic_span: { ...spans.semantic_span },
      render_span: { ...spans.render_span },
      blend_span: { ...spans.blend_span },
    };
  }

  function deriveControlMargins(spans) {
    const rate = state.project?.canonical_sample_rate || 48_000;
    const semantic = spans.semantic_span;
    const renderSamples = Math.max(
      semantic.start_sample - spans.render_span.start_sample,
      spans.render_span.end_sample - semantic.end_sample
    );
    const blendSamples = Math.max(
      semantic.start_sample - spans.blend_span.start_sample,
      spans.blend_span.end_sample - semantic.end_sample
    );
    elements.renderContextInput.value = String(Math.round((renderSamples / rate) * 1000));
    elements.blendMarginInput.value = String(Math.round((blendSamples / rate) * 1000));
  }

  function updateTimeReadout() {
    const rate = state.project?.canonical_sample_rate || 48_000;
    const sample = Math.round(state.playheadSample || 0);
    elements.timeDisplay.textContent = formatClock(sample / rate);
    elements.sampleDisplay.textContent = state.project ? `sample ${sample.toLocaleString("ja-JP")}` : "sample —";
  }

  function auditionLabel() {
    if (state.auditionMode === "contextA") return t("Context A: 現在の採用状態");
    if (state.auditionMode === "contextB") return t("Context B: 仮追加（未採用）");
    if (state.auditionMode === "B") return "B: Candidate";
    if (state.auditionMode === "track") return `Monitor: ${trackLabel(state.monitorRole)}`;
    return "A: Current Cover";
  }

  function trackLabel(role) {
    return TRACKS.find((track) => track.role === role)?.label || role;
  }

  function formatRate(rate) {
    return rate ? `${Number(rate).toLocaleString("ja-JP")} Hz` : "—";
  }

  function formatDurationSamples(samples) {
    const rate = state.project?.canonical_sample_rate || 48_000;
    return `${(Math.max(0, samples) / rate).toFixed(3)} s`;
  }

  function formatCompactDuration(samples, rate) {
    return `${(samples / Math.max(1, rate)).toFixed(2)} s`;
  }

  function formatSpan(span) {
    if (!span) return "[—, —)";
    return `[${Number(span.start_sample).toLocaleString("ja-JP")}, ${Number(span.end_sample).toLocaleString("ja-JP")})`;
  }

  function formatClock(seconds) {
    const milliseconds = Math.round(Math.max(0, Number(seconds) || 0) * 1000);
    const minutes = Math.floor(milliseconds / 60000);
    const remainder = (milliseconds % 60000) / 1000;
    return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(3).padStart(6, "0")}`;
  }

  function formatShortTime(sample) {
    const rate = state.project?.canonical_sample_rate || 48_000;
    const seconds = sample / rate;
    const minutes = Math.floor(seconds / 60);
    return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
  }

  function formatCompactTime(sample) {
    return formatShortTime(sample);
  }

  function formatRulerTime(seconds, tickSeconds) {
    const decimals = Math.min(5, Math.max(0, Math.ceil(-Math.log10(tickSeconds))));
    const scale = 10 ** decimals;
    const ticks = Math.round(seconds * scale);
    const minutes = Math.floor(ticks / (60 * scale));
    const remainder = ticks % (60 * scale) / scale;
    return `${minutes}:${remainder.toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0")}`;
  }

  function niceInterval(raw) {
    if (!Number.isFinite(raw) || raw <= 0) return 1;
    const exponent = Math.floor(Math.log10(raw));
    const fraction = raw / 10 ** exponent;
    const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
    return niceFraction * 10 ** exponent;
  }

  function safeDownloadName(value) {
    const cleaned = String(value || "vocal-repair")
      .replace(/[<>:"/\\|?*\u0000-\u001f]/g, "-")
      .replace(/\s+/g, " ")
      .trim();
    return cleaned || "vocal-repair";
  }

  function isWav(file) {
    return Boolean(file && /\.wav$/i.test(file.name));
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, Number(value) || 0));
  }

  function setBusy(active) {
    state.busyCount = Math.max(0, state.busyCount + (active ? 1 : -1));
    document.body.classList.toggle("is-busy", state.busyCount > 0);
    if (elements.selectAtPlayhead) {
      elements.selectAtPlayhead.disabled = !state.project?.tracks?.current_cover
        || state.alignmentEditMode || state.busyCount > 0;
    }
  }

  function setConnectionState(connectionState, label) {
    elements.connectionBadge.dataset.state = connectionState;
    elements.connectionBadge.querySelector("span:last-child").textContent = label;
  }

  function setStatus(message, statusState = "idle") {
    elements.statusMessage.dataset.state = statusState;
    elements.statusMessage.querySelector("span:last-child").textContent = message;
  }

  function showToast(title, message = "", type = "success") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    const copy = document.createElement("div");
    const heading = document.createElement("strong");
    heading.textContent = title;
    copy.append(heading);
    if (message) {
      const paragraph = document.createElement("p");
      paragraph.textContent = message;
      copy.append(paragraph);
    }
    const close = document.createElement("button");
    close.type = "button";
    close.setAttribute("aria-label", t("通知を閉じる"));
    close.textContent = "×";
    close.addEventListener("click", () => toast.remove());
    toast.append(copy, close);
    elements.toastRegion.append(toast);
    setTimeout(() => toast.remove(), type === "error" ? 8_000 : 4_500);
  }

  function handleError(error, fallback, showNotification = true) {
    const message = error instanceof Error ? error.message : String(error);
    const details = error?.details && Object.keys(error.details).length
      ? Object.entries(error.details).map(([key, value]) => `${key}: ${value}`).join(" · ")
      : "";
    console.error(fallback, error);
    setStatus(`${fallback}: ${message}`, "error");
    if (showNotification) showToast(fallback, details || message, "error");
  }

  function handleKeyboardShortcuts(event) {
    if (event.key === "Escape" && state.alignmentDrag) {
      event.preventDefault();
      cancelAlignmentDrag();
      return;
    }
    if (event.key === "Escape" && state.alignmentEditMode && !state.alignmentBusy) {
      event.preventDefault();
      leaveAlignmentEditMode();
      return;
    }
    const target = event.target;
    if (event.defaultPrevented || event.isComposing || target?.isContentEditable) return;
    if (event.code === "Space" && target?.closest?.("button, [role=button], summary, a[href], audio")) return;
    const editing = target instanceof HTMLInputElement || target instanceof HTMLSelectElement || target instanceof HTMLTextAreaElement;
    if (event.key === "Escape" && !editing && !target?.isContentEditable && !elements.newProjectDialog.open
        && cancelTransientRepairSelection()) {
      event.preventDefault();
      return;
    }
    if (event.code === "Space" && !editing && !elements.newProjectDialog.open) {
      event.preventDefault();
      if (state.playing) stopPlayback(true);
      else playFrom(state.playheadSample);
      return;
    }
    if (editing || elements.newProjectDialog.open) return;
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) {
        if (!elements.redoButton.disabled) moveHistory("redo");
      } else if (!elements.undoButton.disabled) moveHistory("undo");
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
      event.preventDefault();
      if (!elements.redoButton.disabled) moveHistory("redo");
      return;
    }
    if (event.key === "Escape" && state.playing) stopPlayback(true);
  }
})();
