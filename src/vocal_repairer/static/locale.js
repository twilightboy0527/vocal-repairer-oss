(() => {
  "use strict";

  // The Japanese HTML is also the fallback when scripts are unavailable.
  const english = {
    "Vocal Repairer — 音節単位で歌唱を非破壊修復するローカルDAW型エディター": "Vocal Repairer — A local editor for nondestructive vocal repairs, one syllable at a time",
    "タイムラインへ移動": "Skip to timeline",
    "歌唱の局所修復ワークスペース": "Local vocal editor",
    "再生位置から1秒を選択": "Select 1 second from playhead",
    "未選択": "None selected",
    "プロジェクト": "Project",
    "プロジェクトを選択": "Select project",
    "新規": "New",
    "API確認中": "Checking API",
    "編集履歴": "Edit history",
    "元に戻す (Ctrl+Z)": "Undo (Ctrl+Z)",
    "元に戻す": "Undo",
    "やり直す (Ctrl+Shift+Z)": "Redo (Ctrl+Shift+Z)",
    "やり直す": "Redo",
    "修復済みボーカルを書き出す": "Export repaired vocal",
    "作業の流れ": "Workflow",
    "音声": "Audio",
    "修復箇所": "Repairs",
    "聴き比べ": "Compare",
    "書き出し": "Export",
    "音声素材": "Audio files",
    "作業用音声": "Working audio",
    "更新あり": "Updated",
    "元ボーカルと変換後ボーカル": "Original and converted vocals",
    "元ボーカル（Guide素材）": "Original Vocal (Guide)",
    "ファイルを選択": "Choose a file",
    "変換後ボーカル": "Current Cover",
    "補助音声（任意）": "Reference Voice (optional)",
    "任意・ファイルを選択": "Optional · Choose a file",
    "オーディオタイムライン": "Audio timeline",
    "トランスポート": "Playback controls",
    "再生 (Space)": "Play (Space)",
    "再生": "Play",
    "停止": "Stop",
    "A/B試聴": "Compare A and B",
    "縮小": "Zoom out",
    "拡大": "Zoom in",
    "選択範囲を前後の余白とともに表示": "Show the selection with context on each side",
    "選択を拡大": "Fit selection",
    "全体表示": "Fit all",
    "Full-track Repair Session: Project未選択": "Select a project to start a full-track repair session",
    "元ボーカル": "Original Vocal",
    "Guide素材": "Guide",
    "このトラックを試聴": "Listen to this track",
    "Original Vocal波形。ドラッグして範囲選択": "Original Vocal waveform. Drag to select a range.",
    "Original Vocalを追加": "Add Original Vocal",
    "クリックまたはドロップ": "Click or drop a file",
    "位置: 0 ms": "Offset 0 ms",
    "Current Cover波形。ドラッグして修復範囲を選択": "Current Cover waveform. Drag to select a repair range.",
    "変換後ボーカルの位置を調整": "Align Current Cover",
    "修復用Guideとの位置を合わせます。修復箇所を作成する前に使用してください。": "Align the guide before creating any repairs.",
    "位置を調整 · Guideとの位置合わせ": "Drag to align with the guide",
    "Current Coverを追加": "Add Current Cover",
    "補助音声": "Reference Voice",
    "任意": "Optional",
    "Reference Voice波形。ドラッグして範囲選択": "Reference Voice waveform. Drag to select a range.",
    "Reference Voiceを追加": "Add Reference Voice",
    "任意・クリックまたはドロップ": "Optional · Click or drop a file",
    "Guideとの位置合わせ": "Align with guide",
    "必要なら変換後ボーカル上端を掴み、元ボーカルとの位置を合わせます。": "Drag the top edge of Current Cover to align it with Original Vocal.",
    "修復表示": "Repair view",
    "位置を調整": "Align",
    "sample単位で調整": "Adjust by sample",
    "位置（samples）": "Offset (samples)",
    "下書きに反映": "Apply to draft",
    "0に戻す": "Reset to zero",
    "この位置で確定": "Confirm alignment",
    "キャンセル": "Cancel",
    "修復範囲を選ぶ": "Select repair range",
    "タイムラインを横スクロール": "Scroll timeline horizontally",
    "選択範囲と修復箇所の追加": "Select a range and add a repair",
    "範囲をドラッグして選択": "Drag to select a range",
    "区間表示の凡例": "Range colors",
    "変換後ボーカル（下段の紫の波形）をドラッグして修復範囲を選択してください。": "Drag on the purple Current Cover waveform to select a repair range.",
    "同じ範囲を変換後ボーカルの修復対象にする": "Use this range on Current Cover",
    "Local Vevo2向けに生成範囲を自動調整（Session Repairのみ）": "Adjust the render range for Local Vevo2 (session repairs only)",
    "選択範囲を同時刻Repairとして追加": "Add repair with aligned guide",
    "修復箇所・候補・比較": "Repairs, candidates and comparison",
    "波形をドラッグして": "Drag on a waveform",
    "最初の修復範囲を作成します。": "to select your first repair.",
    "修復候補": "Candidates",
    "Candidateはまだありません。": "No candidates yet.",
    "比較・判断": "Listen and decide",
    "Candidate未選択": "No candidate selected",
    "選択中Candidateのプレビュー波形": "Preview waveform of the selected candidate",
    "Manual import待ち": "Waiting for manual import",
    "Project文脈での仮試聴": "Listen in context",
    "Context A · 現在の採用状態": "Context A · Current edit",
    "Context B · 選択候補を仮追加": "Context B · With candidate",
    "Context Bは試聴専用です。Candidateは採用されません。Candidate素材の試聴は上のBを使用します。": "Context B previews the edit without adopting it. Use B above to hear just the candidate.",
    "候補の音量調整": "Candidate volume",
    "候補の音量を耳で調整": "Adjust by ear",
    "音量": "Volume",
    "候補の音量 dB": "Candidate volume in dB",
    "候補の音量スライダー": "Candidate volume slider",
    "小さく −0.5 dB": "Quieter −0.5 dB",
    "大きく +0.5 dB": "Louder +0.5 dB",
    "自動合わせ": "Match volume",
    "0 dBに戻す": "Reset to 0 dB",
    "調整したBを試聴": "Preview adjusted B",
    "この音量で候補を保存": "Save at this volume",
    "調整・試聴だけでは保存も採用もされません。": "Adjusting and listening leave the candidate unsaved and unadopted.",
    "採用・不採用は候補行または下の詳細操作から明示的に行います。": "Choose Adopt or Reject in the candidate row. You can also adopt in the inspector below.",
    "修復インスペクター": "Repair inspector",
    "音節を修復": "Repair a syllable",
    "範囲未選択": "No selection",
    "修復対象": "Repair range",
    "解除": "Clear",
    "修復意図": "Repair details",
    "ラベル": "Label",
    "例：サビ「いーいー」": "e.g. Chorus, second word",
    "問題の種類": "Issue",
    "発音": "Pronunciation",
    "音高": "Pitch",
    "タイミング": "Timing",
    "声質": "Timbre",
    "複合": "Multiple",
    "目標の歌詞・発音": "Target lyrics or pronunciation",
    "この部分をどう発音させたいか": "How should this passage sound?",
    "修復方式": "Repair method",
    "権利処理済みWAVを手動で読み込みます": "Import a WAV you have permission to use",
    "手動alignment · shifted_src=False": "Manual alignment · shifted_src=False",
    "実験": "Experimental",
    "歌詞・音素・F0・duration": "Lyrics, phonemes, F0 and duration",
    "修復リージョンを作成": "Create repair region",
    "Render範囲をクリップ化": "Make a clip from the render range",
    "GUIDEのWAVを選択／変更": "Choose or replace GUIDE WAV",
    "TARGETのWAVを選択／変更": "Choose or replace TARGET WAV",
    "このAdapterでは声質参照もCurrent Coverです。別のReference Voiceトラックは使用しません。source変更後は修復リージョンを作成し直してください。": "This adapter uses Current Cover for the voice reference. It ignores the separate Reference Voice track. Recreate the repair region after changing the source.",
    "Renderを全フレーズへ設定": "Set render to the full phrase",
    "Renderは上の範囲入力で指定し、リージョン作成時に固定します。現在は全フレーズ・30秒以内のみ。Semantic / Blendは変更しません。": "Set the render range above. Creating the region locks it. Only full phrases up to 30 seconds are supported. Semantic and Blend stay unchanged.",
    "Alignment offset（sample・必須）": "Alignment offset (samples, required)",
    "ケースごとに指定（＋は後方）": "Positive values shift later",
    "このGUIDE/TARGETと手動offsetを確認した": "I checked this GUIDE, TARGET and manual offset.",
    "不足部分のTARGET保持を確認・許可した（必要な場合のみ）": "I authorize keeping TARGET audio in any uncovered portion, if needed.",
    "自然出力は保持されます。配置後のrender超過分はCandidateに含まれません。不足部分が非無音で保持未確認なら登録を停止します。": "The raw output is preserved. The candidate excludes any overrun beyond the render range after placement. If a gap contains audible TARGET audio, confirm retention before registering the candidate.",
    "この隔離runtime実験を1回許可する（Production承認ではない／OSネットワーク遮断は未確立）": "I authorize one isolated experiment. Production remains unapproved. OS network isolation is unverified.",
    "Vevo2 Candidateを1個生成": "Generate one Vevo2 candidate",
    "Candidate WAVを読み込む": "Import candidate WAV",
    "クリックまたはドロップ · 全長またはRender範囲のPCM16 WAV": "Choose or drop a PCM16 WAV covering the full track or the render range",
    "修復リージョン作成後に利用できます": "Create a repair region first",
    "品質を評価・順位付け": "Evaluate and rank",
    "未評価": "Unevaluated",
    "未作成": "Pending",
    "状態なし": "No status",
    "候補を試聴して選択": "Listen and choose",
    "どちらが元の歌唱を保ったまま、発音を正しく修正できていますか？": "Which candidate corrects the pronunciation while preserving the original performance?",
    "Blind Candidate選択": "Blind candidate selection",
    "レビュー結果を確定": "Confirm review",
    "未実行": "Pending",
    "BURST_NOISEを実行": "Run BURST_NOISE",
    "このCandidateを採用": "Adopt this candidate",
    "Overlay Preview（未登録・未採用）": "Overlay preview (unregistered and unadopted)",
    "PCM16 WAVを無変換で使用。sample rate / channelsは一致必須。座標は整数・半開区間です。": "Use PCM16 WAV files with matching sample rates and channel counts. No conversion is applied. Sample ranges use integers and exclude the end point.",
    "SOURCE波形：ドラッグでstart/endを指定": "SOURCE waveform. Drag to set start and end.",
    "SOURCE WAVを選択すると全体波形を表示します。": "Choose a SOURCE WAV to see the full waveform.",
    "TARGET波形の操作": "TARGET waveform action",
    "placement（クリック／ドラッグ）": "Placement (click or drag)",
    "attenuation（範囲ドラッグ）": "Attenuation (drag a range)",
    "TARGET波形：選択した操作で配置または減衰範囲を指定": "TARGET waveform. Set placement or attenuation using the selected action.",
    "TARGET WAVを選択すると全体波形を表示します。": "Choose a TARGET WAV to see the full waveform.",
    "SOURCE end sample（含まない）": "SOURCE end sample (exclusive)",
    "TARGETの指定範囲だけ減衰": "Attenuate only the selected TARGET range",
    "attenuation end（含まない）": "Attenuation end (exclusive)",
    "TARGET gain dB（減衰範囲だけ）": "TARGET gain in dB (attenuated range only)",
    "Case 04 テスト用数値を入力": "Fill in example values for case 04",
    "入力例は数値のみ。対応する既存SOURCE/TARGET WAVは自分で選択してください。": "The example fills in numbers only. Choose the matching SOURCE and TARGET files yourself.",
    "Previewを生成": "Generate preview",
    "Preview未生成。Candidateには登録しません。": "Generate a preview to listen. It will stay separate from the candidates.",
    "Overlay Preview試聴（Candidateではありません）": "Listen to the overlay preview, which is separate from the candidates",
    "Preview WAVを保存": "Save preview WAV",
    "Repair RegionをWAV書き出し": "Export repair region as WAV",
    "Repair Composerは`blend_span`外のCurrent Coverを変更しません。": "Current Cover stays unchanged outside the blend range.",
    "解析・生成": "Analysis and generation",
    "未接続": "Unavailable",
    "文": "T",
    "歌詞・音素解析": "Analyze lyrics and phonemes",
    "F0抽出・編集": "Extract and edit F0",
    "Candidate自動生成": "Generate candidates automatically",
    "標準経路はmodel-freeです。Vevo2は明示許可した隔離実験のみ。Production modelはロード・実行しません。": "The default workflow runs without models. Vevo2 requires explicit approval for an isolated experiment. Production models stay disabled.",
    "プロジェクトを選択してください。": "Select a project.",
    "整数sample · half-open spans": "Integer samples · End exclusive",
    "修復プロジェクトを作成": "Create a project",
    "閉じる": "Close",
    "プロジェクト名": "Project name",
    "例：Vocal Repair 01": "e.g. Vocal Repair 01",
    "Phase 1の範囲": "Manual repair",
    "Dry vocal、mono processing、manual Candidateによる非破壊修復を検証します。": "Use dry vocals and manual candidates. The editor processes a mono copy and preserves your source file.",
    "作成": "Create",
    "使い方": "Quick start",
    "表示言語": "Language",
    "最初の手動修復": "Your first manual repair",
    "使い方を閉じる": "Close quick start",
    "ボーカルを読み込む": "Load your vocal",
    "新規プロジェクトを作り、直したい歌声のPCM16 WAVを「変換後ボーカル」に追加します。": "Create a project and add the vocal you want to fix to Current Cover as a 16-bit PCM WAV.",
    "直す箇所を選ぶ": "Mark the word",
    "紫の波形をドラッグし、下の「修復方式」で「修復リージョンを作成」を押します。": "Drag across the purple waveform. Scroll to Repair method and choose Create repair region.",
    "修正済みの音声を試聴する": "Listen in context",
    "「Candidate WAVを読み込む」で同じ長さ・位置の修正済み音声を選び、Context AとBで聴き比べます。": "Use Import candidate WAV to load an aligned, corrected copy of the same length. Compare Context A and B.",
    "新規プロジェクト": "New project",
    "書き出しに反映するのは「採用」した候補だけです。": "Only candidates you choose with Adopt reach the export.",
    "元ボーカルを試聴": "Listen to Original Vocal",
    "変換後ボーカルを試聴": "Listen to Current Cover",
    "補助音声を試聴": "Listen to Reference Voice"
  };

  const languageKey = "vocal-repairer.language";
  const guideKey = "vocal-repairer.quick-start-dismissed";
  const picker = document.getElementById("languageSelect");
  const guide = document.getElementById("quickStart");
  const toggle = document.getElementById("quickStartToggle");

  function preference(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  }

  function remember(key, value) {
    try { localStorage.setItem(key, value); } catch { /* Use this tab's preference. */ }
  }

  const saved = preference(languageKey);
  let lang = saved === "ja" || saved === "en" ? saved
    : /^ja(?:-|$)/i.test(navigator.language) ? "ja" : "en";

  function t(text) {
    if (typeof text !== "string") return text;
    if (lang === "en" && Object.hasOwn(english, text)) return english[text];
    return window.VRMessages?.(text, lang) ?? text;
  }

  // Bind the original markup before app.js renders any user data.
  // Updating individual text nodes preserves input values and focus.
  const labels = [];
  function bind(node, key) {
    const ja = node[key];
    const source = ja.trim();
    if (!Object.hasOwn(english, source)) return;
    const en = ja.replace(source, () => english[source]);
    labels.push(() => {
      if (node[key] !== ja && node[key] !== en) return;
      const value = lang === "ja" ? ja : en;
      if (node[key] !== value) node[key] = value;
    });
  }

  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) bind(walker.currentNode, "data");
  for (const element of document.querySelectorAll("[aria-label], [title], [placeholder], meta[name=description]")) {
    for (const name of ["aria-label", "title", "placeholder", "content"]) {
      const attribute = element.getAttributeNode(name);
      if (attribute) bind(attribute, "value");
    }
  }

  function apply() {
    document.documentElement.lang = lang;
    picker.value = lang;
    for (const update of labels) update();
  }

  function setLanguage(next) {
    if (next !== "en" && next !== "ja") return;
    remember(languageKey, next);
    if (lang === next) return;
    lang = next;
    apply();
    document.dispatchEvent(new CustomEvent("vr-language-change", { bubbles: true, detail: { lang } }));
  }

  window.VRLocale = Object.freeze({ t, apply, setLanguage, get lang() { return lang; } });
  picker.addEventListener("change", () => setLanguage(picker.value));
  apply();

  function showGuide(open) {
    guide.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    if (!open) remember(guideKey, "1");
  }

  if (!preference(guideKey) && !preference("vocal-repairer.active-project")) showGuide(true);
  toggle.addEventListener("click", () => {
    showGuide(guide.hidden);
    if (!guide.hidden) {
      guide.scrollIntoView({ block: "start" });
      document.getElementById("quickStartTitle").focus({ preventScroll: true });
    }
  });
  document.getElementById("quickStartClose").addEventListener("click", () => {
    showGuide(false);
    toggle.focus();
  });
  document.getElementById("quickStartNew").addEventListener("click", () => {
    const button = document.getElementById("newProjectButton");
    button.focus();
    button.click();
  });
  document.getElementById("newProjectDialog").addEventListener("close", () => {
    if (document.getElementById("projectSelect").value) showGuide(false);
  });
  document.getElementById("projectSelect").addEventListener("change", (event) => {
    if (event.target.value) showGuide(false);
  });
})();
