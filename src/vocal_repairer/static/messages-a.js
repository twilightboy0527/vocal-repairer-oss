(() => {
  "use strict";

  // Translate UI messages only. Names, file paths, sample ranges and server
  // diagnostics interpolated into these templates must survive unchanged.
  const messages = new Map(Object.entries({
    "ローカルAPIへ接続できません": "Could not connect to the local API",
    "Guideなしで手動修復を作成できます。同時刻の修復には元ボーカルを追加してください。": "Manual repairs are available. Add Original Vocal for a time-aligned repair.",
    "一時停止": "Pause",
    "再生": "Play",
    "API未接続": "API offline",
    "session tokenを取得できません": "Could not get a session token",
    "session tokenが空です": "The session token is empty",
    "音量試聴の応答が不正です": "Invalid volume preview response",
    "ローカルサーバーを起動してから再試行してください。": "Start the local server and try again.",

    // Overlay preview
    "入力変更後はPreviewを再生成してください。Candidate未登録。": "Inputs changed. Generate a new preview. No candidate has been added.",
    "Previewの再生に失敗しました。保存先と接続を確認してください。": "Could not play the preview. Check the file location and connection.",
    "非負整数sample": "a whole number of samples, zero or greater",
    "数値": "a number",
    "WAVファイルを読み込めません": "Could not read the WAV file",
    "Current Coverを読み込んだProjectを選択してください": "Select a project with a Current Cover track",
    "Projectが切り替わりました。Previewを再実行してください": "The active project changed. Generate the preview again.",
    "SOURCE / TARGET WAVを選択してください": "Choose both the SOURCE and TARGET WAV files",
    "Preview入力は合計47 MiB以下にしてください": "The two preview files must total 47 MiB or less",
    "startはend未満にしてください": "Start must be earlier than end",
    "Preview生成中（無変換・Candidate未登録）…": "Generating preview without conversion or candidate registration…",
    "Repair準備の応答が不正です": "Invalid response while preparing the repair",
    "Project応答が一致しません": "The response belongs to a different project",
    "Repair準備後にProjectが変更されました。Previewを再実行してください": "The project changed after repair setup. Generate the preview again.",
    "生成時provenanceを確認できません。Previewは表示しません": "Preview hidden because its origin could not be verified.",
    "PCM16 WAVが必要です": "Use a 16-bit PCM WAV file",
    "WAVが途中で切れています": "The WAV file is incomplete",
    "WAV chunkが範囲外です": "A WAV chunk extends beyond the file",
    "波形表示はmono/stereo PCM16 WAVのみ対応です（無変換）": "This waveform view requires mono or stereo PCM16 WAV. It does not convert files.",
    "波形読込中…": "Loading waveform…",
    "WAV未選択": "No WAV selected",
    "47 MiB以下のWAVを指定してください": "Choose a WAV file of 47 MiB or less",

    // Projects, track imports and session readiness
    "新規プロジェクトを作成してください。": "Create a project to get started.",
    "プロジェクトを選択": "Select project",
    "プロジェクトはありません": "No projects yet",
    "プロジェクトを読み込んでいます…": "Loading project…",
    "プロジェクトを読み込みました。": "Project loaded.",
    "プロジェクトを読み込めません": "Could not load the project",
    "project responseが不正です": "Invalid project response",
    "プロジェクトを作成しています…": "Creating project…",
    "プロジェクトを作成しました": "Project created",
    "Original VocalとCurrent Coverを追加してください。": "Add Original Vocal and Current Cover.",
    "プロジェクトを作成できません": "Could not create the project",
    "プロジェクトが必要です": "Project required",
    "先に新規プロジェクトを作成してください。": "Create a new project first.",
    "PCM16 WAVを選択してください": "Choose a 16-bit PCM WAV file",
    "Phase 1の標準ライブラリ実装はWAVのみ対応します。": "The built-in importer supports WAV files only.",
    "未選択": "None selected",
    "Full-track Repair Session: Project未選択": "Select a project to start a full-track repair session",
    "Original Vocal未読込": "Original Vocal missing",
    "Current Cover未読込": "Current Cover missing",
    "canonical形式が不正": "Invalid working audio format",
    "canonical仕様が不一致": "Working audio formats differ",
    "不一致": "Mismatch",
    "YES（同じcanonical sample grid。音響同期は未検証）": "Yes (shared sample grid, timing unverified)",
    "確認中／取得不可（Session操作不可）": "Pending or unavailable (session controls disabled)",
    " | 全体長は異なります。修復に使うGuide範囲は作成時に確認します。": " | Track lengths differ. The guide range will be checked when you add a repair.",
    "任意・ファイルを選択": "Optional · Choose a file",
    "ファイルを選択": "Choose a file",

    // Repairs, candidate actions and levels
    "波形をドラッグして": "Drag on a waveform",
    "最初の修復範囲を作成します。": "to select your first repair.",
    "spanなし": "No range",
    "選択区間": "Selected range",
    "採用済み": "Adopted",
    "未採用": "Not adopted",
    "取消": "Cancel",
    "別の修復箇所": "another repair",
    "候補だけ聴くことはできますが、Context B・音量調整・同時採用はできません。再生成では解消しません。": "You can still play the clip. Context B, volume adjustment and adopting both repairs are unavailable. Regenerating will not resolve the conflict.",
    "近くに採用済みの修復があります。Bは両方を含む完成形です。つなぎ余白は混合されます。聴いてからAdoptしてください。": "A nearby repair is already adopted. Context B includes both edits and blends their overlapping edges. Listen before choosing Adopt.",
    "Candidateはまだありません。": "No candidates yet.",
    "修復リージョンを選択してください。": "Select a repair region.",
    "決": "★",
    "候補だけ聴く": "Play clip",
    "音量を調整": "Adjust volume",
    "スライダーやdB入力で調整し、Bで聴いてから保存できます。調整前は残します。": "Use the slider or enter dB, then preview B before saving. The original stays available.",
    "調整前の音声は残しています。選ぶと比較できます。採用はAdoptで明示的に行います。": "Select an earlier version to compare it. Choose Adopt to use it.",
    "Candidate未選択": "No candidate selected",
    "Candidate選択待ち": "Select a candidate",
    "Repair未選択": "No repair selected",

    // Evaluation and review
    "証拠未完了": "Evidence incomplete",
    "評価済み": "Evaluated",
    "未評価": "Unevaluated",
    "実験": "Experimental",
    "内部": "Internal",
    "順位待ち": "Ranking pending",
    "未作成": "Pending",
    "状態なし": "No status",
    "NO_OP / 評価対象外": "NO_OP / Excluded from evaluation",
    "完了": "Complete",
    "未完了": "Pending",
    "どちらが元の歌唱を保ったまま、発音を正しく修正できていますか？": "Which candidate corrects the pronunciation while preserving the original performance?",
    "試聴して選択": "Listen and select",
    "選択対象外": "Ineligible",
    "未実行": "Pending",
    "記録済み": "Recorded",

    // Selection and guide alignment
    "保存済みの修復を表示中": "Viewing saved repair",
    "修復対象：変換後ボーカル": "Repair target · Current Cover",
    "選択元：元ボーカル（Guide素材）": "Selected on Original Vocal (guide)",
    "修復対象の確認が必要です": "Confirm the repair target",
    "Repair選択中": "Repair selected",
    "新規選択": "New selection",
    "範囲をドラッグして選択": "Drag to select a range",
    "範囲未選択": "No selection",
    "この選択範囲をRepairとして追加できます。": "Ready to add this range as a repair.",
    "位置調整中です。確定またはキャンセルしてから修復範囲を選択してください。": "Confirm or cancel alignment before selecting a repair range.",
    "変換後ボーカルを読み込んでください。": "Load Current Cover.",
    "変換後ボーカル（下段の紫の波形）をドラッグして修復範囲を選択してください。": "Drag on the purple Current Cover waveform to select a repair range.",
    "保存済みの修復を確認中です。別の箇所を追加するには、変換後ボーカルの波形で新しく範囲を選択してください。": "Viewing a saved repair. Select a new range on Current Cover to add another.",
    "元ボーカル（Guide素材）": "Original Vocal (Guide)",
    "補助音声": "Reference Voice",
    "不明（選択元の記録なし）": "an unknown track",
    "追加できません。選択範囲と変換後ボーカルの識別情報を照合できません（選択の識別情報なし）。": "Missing selection details. Select the range on Current Cover again.",
    "追加できません。選択時と現在のProject／変換後ボーカルの状態が一致しません。": "The project or Current Cover changed. Select the range again.",
    "追加できません。元ボーカル／変換後ボーカルの時間軸確認が未完了です。": "Wait for the Original Vocal and Current Cover timeline check to finish.",
    "追加できません。元ボーカル／変換後ボーカルの音声仕様が修復条件を満たしていません。": "Original Vocal and Current Cover need compatible audio formats for this repair.",
    "同じ時刻の範囲を変換後ボーカルの修復対象にしました。まだ追加・生成はしていません。": "Selected the same time range on Current Cover. No repair or candidate has been created.",

    // Experimental generation
    "隔離Vevo2実験が設定済み · 未承認Candidateのみ生成": "Isolated Vevo2 configured · Candidates require approval",
    "生成は無効です。サーバー起動時に --vevo2-runtime-root で既存の隔離runtimeを指定してください。": "Generation disabled. Start the server with --vevo2-runtime-root pointing to an existing isolated runtime.",
    "自動推定・既定値なし。0の場合も明示入力してください。": "Enter the offset, even if it is 0. There is no estimate or default.",
    "隔離runtime未設定": "Isolated runtime not configured",
    "sourceと範囲を指定し、修復リージョンを作成／選択してください。": "Choose the source and range, then create or select a repair region.",
    "現在のTARGETでリージョンを作成し直してください。": "Recreate the region using the current TARGET.",
    "GUIDEを読み込んでリージョンを作成し直してください。": "Load GUIDE and recreate the region.",
    "範囲が変更されています。リージョンを作成し直してください。": "The range changed. Recreate the region.",
    "全フレーズrender（30秒以内）が必要です。": "Render must cover the entire phrase, up to 30 seconds.",
    "このケースの整数sample offsetを入力してください。": "Enter a whole-sample offset for this repair.",
    "alignment確認と今回1回の実験許可が必要です。": "Confirm the alignment and authorize one experimental run.",
    "生成中です。再実行せず完了を待ってください。": "Generation in progress. Wait for it to finish before starting another run.",
    "Vevo2 FM-only Candidateを1回生成しています…": "Generating one Vevo2 FM-only candidate…",
    "Vevo2 Candidateを登録しました": "Vevo2 candidate added",
    "未採用です。既存Audition Bで試聴してください。": "Preview it with Audition B. Adoption is a separate step.",
    "Vevo2生成完了。自動採用・評価はしていません。": "Vevo2 generation complete. Evaluation and adoption remain pending.",
    "Vevo2生成を完了できません。自動再試行はしません。通信切断時は再読込でCandidate一覧を確認してください": "Vevo2 generation failed. There is no automatic retry. If disconnected, reload and check the candidate list.",
    "凍結済みGUIDEとTARGETの対応・今回1回の隔離Vevo2 FM-only実験を確認しますか？\n": "Confirm the fixed GUIDE and TARGET alignment and authorize one isolated Vevo2 FM-only run?\n",
    "自動alignment・再試行・採用は行いません。Audition Bは全尺合成ではなくCandidate clipです。": "There is no automatic alignment, retry or adoption. Audition B plays only the candidate clip.",
    "局所Vevo2 Candidateを1回生成しています…": "Generating one local Vevo2 candidate…",
    "局所Candidateを登録しました": "Local candidate added",
    "未採用です。Audition Bはrender長のCandidate clipです。": "The candidate is awaiting adoption. Audition B plays the clip for the Render range.",
    "局所生成完了。quality評価・採用は別操作です。": "Local generation complete. Evaluate and adopt separately.",
    "局所生成に失敗しました。自動再試行はしません。通信切断時はCandidate一覧を確認してください": "Local generation failed. There is no automatic retry. If disconnected, check the candidate list.",

    // Server validation errors
    "source: PCM16 WAVファイルを指定してください": "Choose a PCM16 WAV file for SOURCE",
    "target: PCM16 WAVファイルを指定してください": "Choose a PCM16 WAV file for TARGET",
    "SOURCE/TARGETのsample rate・channelsを一致させてください（自動変換なし）": "SOURCE and TARGET must have the same sample rate and channel count. There is no automatic conversion.",
    "この区間はLocal Vevo2の30秒以内の生成範囲に収まりません": "This range exceeds the 30-second Local Vevo2 limit.",
    "このtrack/区間では現在のLocal Vevo2互換windowを作れません": "This track and range cannot fit a compatible Local Vevo2 render window.",
    "Projectが変更されています。再読み込みしてから音量補正してください": "The project changed. Reload before adjusting volume.",
    "この設定では音声が変わりません。元の候補をそのまま使えます": "These settings leave the audio unchanged. Use the original candidate.",
    "音量補正には現在のProject revision/headが必要です": "Volume adjustment requires the current project revision and history head.",
    "音量補正のProject revision/headが不正です": "Invalid project revision or history head for volume adjustment.",
    "音量は-24〜+24 dBの数値で指定してください": "Enter a volume between −24 and +24 dB.",
    "音量補正は採用前に行ってください。採用済みの音声は変更しません": "Adjust the volume before adoption. Adopted audio stays unchanged.",
    "NO_OPは元音声をそのまま保持します": "NO_OP preserves the original audio.",
    "CandidateのCurrent Cover identityが一致しません": "The candidate belongs to a different Current Cover.",
    "音量補正の音声形式・長さが一致しません": "Volume adjustment requires matching audio formats and lengths.",
    "修復区間が無音のため、音量を安全に合わせられません": "The repair range is silent. Safe volume matching is unavailable.",
    "自動合わせが±24 dBを超えます。手動で調整してください": "Automatic matching exceeds ±24 dB. Adjust the volume manually.",
    "この音量では音割れします。音量を下げてください。保存はしていません": "This level would clip. Lower the volume. Nothing was saved.",
    "修復対象そのものが採用済みの範囲と重なっています。つなぎ余白だけの重なりではありません": "The repair overlaps an adopted region beyond the blend margins.",
  }));

  // Only replace the two built-in fallbacks, never run the dictionary over a
  // user-supplied repair label (which might itself be a valid UI message).
  function repairLabel(label) {
    return label === "選択区間" || label === "別の修復箇所" ? messages.get(label) : label;
  }

  const overlayFields = new Map(Object.entries({
    overlayStart: "SOURCE start",
    overlayEnd: "SOURCE end",
    overlayPlacement: "TARGET placement",
    overlayAttStart: "attenuation start",
    overlayAttEnd: "attenuation end",
    overlaySourceGain: "SOURCE gain",
    overlayTargetGain: "TARGET gain",
  }));

  window.VRMessagesA = function (text) {
    if (typeof text !== "string") return undefined;
    if (messages.has(text)) return messages.get(text);

    // Overlay and its errors. The inner error may already be in English.
    if (text.startsWith("Preview未生成：")) {
      const detail = text.slice("Preview未生成：".length);
      return "Preview failed. " + (messages.get(detail) || detail);
    }
    let match = /^(\w+): 有効な(非負整数sample|数値)を入力してください$/.exec(text);
    if (match) {
      const field = overlayFields.get(match[1]) || match[1];
      return "Enter " + messages.get(match[2]) + " for " + field + ".";
    }
    match = /^実際に聴くファイル：([\s\S]+)\n(\d+ Hz \/ \d+ ch \/ \d+ samples)\nCandidate未登録・未採用$/.exec(text);
    if (match) return "Preview file\n" + match[1] + "\n" + match[2] + "\nNo candidate registered or adopted";
    if (text.endsWith(" samples（全体・自動選択なし）")) {
      return text.replace(/（全体・自動選択なし）$/, " (full file, no automatic selection)");
    }

    // Track names, timeline checks and repairs
    match = /^NO（([^:]+)(: .+)?。自動補正なし）$/.exec(text);
    if (match) return "No (" + (messages.get(match[1]) || match[1]) + (match[2] || "") + ", no automatic correction)";
    match = /^(Original Vocal|Current Cover|Reference Voice)(を取り込んでいます…|を追加しました|のcanonical audioを作成しました。|を追加できません)$/.exec(text);
    if (match) {
      const track = match[1];
      switch (match[2]) {
        case "を取り込んでいます…": return "Importing " + track + "…";
        case "を追加しました": return track + " added";
        case "のcanonical audioを作成しました。": return "Created working audio for " + track + ".";
        case "を追加できません": return "Could not add " + track;
      }
    }
    match = /^修復 (\d+)$/.exec(text);
    if (match) return "Repair " + match[1];
    match = /^([\s\S]+)の局所Candidateを1回生成$/.exec(text);
    if (match) return "Generate one local candidate for " + repairLabel(match[1]);
    match = /^([\s\S]+)を取り消す$/.exec(text);
    if (match) return "Cancel " + repairLabel(match[1]);
    match = /^採用済みの「([\s\S]+)」と修復対象が重なるか、範囲を確認できません。$/.exec(text);
    if (match) {
      const names = match[1].split("」「").map(repairLabel).join("”, “");
      return "This repair overlaps an adopted repair or the range could not be verified (“" + names + "”). ";
    }
    match = /^調整前・別の音量 \((\d+)\)$/.exec(text);
    if (match) return "Other volume versions (" + match[1] + ")";

    // Ranking and evaluator counts
    match = /^(実験|内部)順位 · (\d+\/\d+ eligible)$/.exec(text);
    if (match) return messages.get(match[1]) + " ranking · " + match[2];
    match = /^(利用可能|実験|未較正|未接続) (\d+)$/.exec(text);
    if (match) {
      const labels = { "利用可能": "Available", "実験": "Experimental", "未較正": "Uncalibrated", "未接続": "Unavailable" };
      return labels[match[1]] + " " + match[2];
    }

    // Selection and the one-attempt generation confirmation
    match = /^(.+)の範囲を選択中です。修復対象は下段の紫の変換後ボーカルです。$/.exec(text);
    if (match) return "You selected " + (messages.get(match[1]) || match[1]) + ". Select the purple Current Cover waveform.";
    match = /^(-?\d+) sample = (-?\d+\.\d+) ms（＋はFMを後方へ配置）$/.exec(text);
    if (match) return match[1] + (Math.abs(Number(match[1])) === 1 ? " sample" : " samples")
      + " = " + match[2] + " ms (positive offsets delay FM)";
    match = /^([\s\S]+)のrender (\[[\d, ]+\))について、$/.exec(text);
    if (match) return repairLabel(match[1]) + " · Render " + match[2] + "\n";
    match = /^このRepairのrender長は現在のVevo2 frame gridと互換ではありません。推論は開始していません (\(render=.+\))$/.exec(text);
    if (match) return "This render length does not match the Vevo2 frame grid. Inference did not start. " + match[1];
    return undefined;
  };
})();
