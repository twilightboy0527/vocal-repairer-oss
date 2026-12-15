(() => {
  "use strict";

  const overlapQuestion = "近くの採用済み修復を残して、この候補も採用しますか？\n";
  const overlapNote = "つなぎ余白が重なる部分は両候補が混合されます。Context Bで聴いた完成形を採用します。";
  const messages = new Map(Object.entries({
    // Alignment and selection
    "Projectを選択してください": "Select a project.",
    "位置調整は修復箇所を作成する前に行ってください": "Align the tracks before creating any repairs.",
    "元ボーカルと変換後ボーカルのcanonical WAVが必要です": "Original Vocal and Current Cover both need WAVs in the project format.",
    "修復用Guideとの位置を合わせます": "Align Current Cover with the guide.",
    "位置を調整できません": "Could not align the tracks",
    "元ボーカルと重なる位置を指定してください": "Choose an offset that overlaps Original Vocal.",
    "未確定": "Unconfirmed",
    "確定済み": "Confirmed",
    "位置合わせ中": "Aligning tracks",
    "位置合わせを反映した修復表示": "Repair view with alignment applied",
    "変換後ボーカルを元ボーカルに合わせてください。確定またはキャンセル後に修復範囲を選べます。": "Align Current Cover with Original Vocal. Confirm or cancel before selecting a repair range.",
    "変換後ボーカル上端を掴み、元ボーカルとの位置を合わせます。": "Drag the top edge of Current Cover to align it with Original Vocal.",
    "Guideとの位置合わせを更新しました。": "Guide alignment updated.",
    "整数sampleを入力してください": "Enter a whole number of samples.",
    "Current Coverが必要です": "Current Cover required",
    "Repair Baseを追加してから範囲を選択してください。": "Add the vocal you want to repair before selecting a range.",
    "修復範囲を選択しました": "Repair range selected",
    "再生位置を移動できません": "Could not move the playhead",
    "選択範囲を取り消しました。": "Selection cleared.",
    "sample範囲が不正です": "Invalid sample range",

    // Repair regions and clips
    "Local Vevo2用の余白値が不正です": "Invalid margins for Local Vevo2",
    "整数msのrender/blend余白を指定してください。": "Enter render and blend margins in whole milliseconds.",
    "Session Repairを作成できません": "Could not create a session repair",
    "Current Coverで範囲を選択し、timebase互換を確認してください。": "Select a range on Current Cover and check that the tracks use compatible timebases.",
    "選択区間": "Selected range",
    "修復リージョンを作成しています…": "Creating repair region…",
    "修復リージョンを作成しました": "Repair region created",
    "Candidateを読み込むか、選択した方式で生成できます。": "Import a candidate or generate one using the selected method.",
    "修復リージョンを作成できません": "Could not create the repair region",
    "修復リージョンを取り消しています…": "Canceling repair region…",
    "修復リージョンを取り消しました": "Repair region canceled",
    "範囲を選び直して新しいRepairを作成できます。": "Select a new range to create another repair.",
    "Repair一覧を更新しました。": "Repair list updated.",
    "修復リージョンを取り消せません": "Could not cancel the repair region",
    "Render範囲をクリップ化しています…": "Creating a clip from the render range…",
    "クリップを作成しました": "Clip created",
    "非破壊クリップをartifact storeへ保存しました。": "Saved a separate clip in the artifact store. The source audio is unchanged.",
    "クリップを作成できません": "Could not create the clip",

    // Candidate import and adoption
    "修復リージョンを選択してください": "Select a repair region",
    "CandidateはRepairへ関連付けて保存します。": "Each candidate is saved with its repair.",
    "PCM16 WAVを選択してください": "Choose a 16-bit PCM WAV file",
    "CandidateはWAVで読み込んでください。": "Import your candidate as a WAV file.",
    "Candidateを検証・取り込み中です…": "Checking and importing candidate…",
    "Candidateを読み込みました": "Candidate imported",
    "A/BでCurrent Coverと比較できます。": "Use A/B to compare the candidate with Current Cover.",
    "Candidateを読み込めません": "Could not import the candidate",
    "Candidate previewを作成できません": "Could not create the candidate preview",
    "先にこの音量で候補を保存してください": "Save the candidate at this volume first",
    "未保存の音量調整は元候補のAdoptには反映されません。": "Adopting the original candidate ignores unsaved volume changes.",
    "この候補は同時採用できません": "This candidate conflicts with an adopted repair",
    [overlapQuestion]: "Keep the nearby repair and adopt this candidate too?\n",
    [overlapNote]: "The two candidates will blend where their fades overlap. You’ll keep the version you heard in Context B.",
    "Candidateを非破壊採用しています…": "Adopting the candidate and preserving the original audio…",
    "Candidateを採用しました": "Candidate adopted",
    "Current Coverは上書きされていません。": "The original Current Cover track is unchanged.",
    "Composition Revisionを更新しました。": "Composition revision updated.",
    "Candidateを採用できません": "Could not adopt the candidate",

    // Volume and rejection
    "調整したBを準備中…（保存・採用はしません）": "Preparing adjusted B… Preview only. Nothing will be saved or adopted.",
    "スライダー／±0.5 dBで調整 → Bを試聴 → この音量で候補を保存。調整だけでは保存も採用もされません。": "Adjust the slider or use ±0.5 dB, listen to B, then save the candidate at this volume. Adjusting alone won’t save or adopt it.",
    "音量は-24〜+24 dBで入力してください。": "Enter a volume change between -24 and +24 dB.",
    "Projectが更新されました。再読込してから音量を調整してください": "The project changed. Reload it before adjusting the volume.",
    "この音量では試聴できません。保存・採用はしていません": "Cannot preview at this volume. Nothing was saved or adopted.",
    "試聴した音量で候補を保存しています…": "Saving candidate at the previewed volume…",
    "試聴した音量の候補を保存しました": "Candidate saved at the previewed volume",
    "調整前は一覧で畳んで残しています。この候補をAdoptすると調整音量が反映されます。": "Expand the list to find the original version. Adopt this candidate to apply the new volume.",
    "音量補正済み・未採用。Bで確認してからAdoptしてください。": "Volume adjusted. Listen to B before choosing Adopt.",
    "音量調整を保存できません": "Could not save the volume adjustment",
    "Candidateの不採用を記録しています…": "Marking candidate as rejected…",
    "CandidateをRejectしました": "Candidate rejected",
    "取り消す場合はUndoを使ってください。": "Use Undo to reverse this change.",
    "Candidateは未採用のまま保存されています。": "The candidate remains available for listening only.",
    "CandidateをRejectできません": "Could not reject the candidate",

    // Evaluation and review
    "Candidate品質をmodel-free評価しています…": "Evaluating candidate quality without a model…",
    "品質評価を記録しました": "Quality evaluation recorded",
    "未接続EvaluatorはEVIDENCE INCOMPLETEとしてNO_OPへ安全側に倒しています。": "Unavailable evaluators trigger EVIDENCE INCOMPLETE and default to NO_OP.",
    "実験的Rankingとblind Human Reviewを作成しました。": "Created an experimental ranking and a blind review.",
    "品質評価を開始できません": "Could not start the quality evaluation",
    "hard failureまたは評価証拠不足のため最終選択できません。": "A failed check or insufficient evidence prevents final selection.",
    "Human Review結果を確定しています…": "Finalizing the review…",
    "レビュー結果を採用しました": "Review decision applied",
    "選択とAdoptionを同じProject revisionへ記録しました。": "Selection and adoption were recorded in the same project revision.",
    "Human Reviewと最終選択を確定しました。": "Review and final selection confirmed.",
    "Human Reviewを確定できません": "Could not finalize the review",
    "BURST_NOISE model-free smokeを実行しています…": "Running the BURST_NOISE smoke test without a model…",
    "BURST_NOISE smokeを記録しました": "BURST_NOISE smoke test recorded",
    "統計的妥当性は未校正です。": "Statistical validity remains uncalibrated.",
    "Synthetic benchmark evidenceを追記しました。": "Added the synthetic benchmark results.",
    "BURST_NOISE smokeを実行できません": "Could not run the BURST_NOISE smoke test",

    // History and export
    "元に戻しています…": "Undoing…",
    "やり直しています…": "Redoing…",
    "元に戻しました": "Change undone",
    "やり直しました": "Change redone",
    "Project historyを移動しました。": "Switched project revision.",
    "元に戻せません": "Could not undo",
    "やり直せません": "Could not redo",
    "Full WAVを書き出しました": "Full WAV exported",
    "Repair Regionを書き出しました": "Repair region exported",
    "WAVを書き出しています…": "Exporting WAV…",
    "WAV exportが完了しました。": "WAV export complete.",
    "WAVを書き出せません": "Could not export the WAV",

    // Playback, candidate badges and accessibility
    "Projectが更新されました。再読込して試聴してください": "The project changed. Reload it before listening.",
    "採用済みの修復とつなぎ範囲が重なっています。候補だけ聴くことはできます": "The blend range overlaps an adopted repair. You can still listen to the candidate alone.",
    "文脈付きの試聴を開始できません。状態が更新された場合はProjectを再読込してください": "Could not start the context preview. Reload the project if it has changed.",
    "この位置には元ボーカルのGuide音声がありません。": "Original Vocal has no guide audio at this position.",
    "音声を再生できません": "Could not play the audio",
    "再生を停止しました。": "Playback stopped.",
    "audio metadataを読み込めません": "Could not load audio metadata",
    "audio loadを中断しました": "Audio loading was interrupted",
    "audio seekを完了できません": "Could not seek to the requested position",
    "audio seekを中断しました": "Seeking was interrupted",
    "Web Audio APIを利用できません": "The Web Audio API is unavailable",
    "元の歌唱を保持": "Keep original vocal",
    "同一音声": "Identical audio",
    "未評価": "Not evaluated",
    "Candidate未選択": "No candidate selected",
    "Context A: 現在の採用状態": "Context A · Current edits",
    "Context B: 仮追加（未採用）": "Context B · With candidate (preview only)",
    "通知を閉じる": "Dismiss notification",
  }));
  messages.set(overlapQuestion + overlapNote, messages.get(overlapQuestion) + messages.get(overlapNote));

  // Match only complete UI messages. Keep names and numeric values verbatim.
  window.VRMessagesB = function (text) {
    if (typeof text !== "string") return undefined;
    if (messages.has(text)) return messages.get(text);
    let match = /^(.+)の波形を取得できません$/.exec(text);
    if (match) return "Could not load the waveform for " + match[1];
    match = /^位置: ([+-]?\d+(?:\.\d+)?) ms$/.exec(text);
    if (match) return "Offset " + match[1] + " ms";
    match = /^選択区間 (\d+:\d{2})$/.exec(text);
    if (match) return "Selected range " + match[1];
    match = /^([\s\S]+)を取り消しますか？\nCandidate・音声ファイルは削除しません。$/.exec(text);
    if (match) {
      const name = match[1] === "選択区間" ? "Selected range" : match[1];
      return "Cancel “" + name + "”?\nAll candidates and audio files will be kept.";
    }
    match = /^Bは ([+-]?\d+(?:\.\d+)?) dB。未保存・未採用です。よければ候補を保存してください。$/.exec(text);
    if (match) return "B is at " + match[1] + " dB. Nothing has been saved or adopted. Save the candidate to keep this volume.";
    match = /^Candidate (.+) は試聴のみ可能です$/.exec(text);
    if (match) return "Candidate " + match[1] + " is available for listening only";
    match = /^(.+)を再生中$/.exec(text);
    if (match) return "Playing " + (messages.get(match[1]) ?? match[1]);
    match = /^音量調整 Candidate (\d+)$/.exec(text);
    if (match) return "Volume-adjusted candidate " + match[1];
    match = /^音量調整済み · ([+-]?\d+(?:\.\d+)?) dB$/.exec(text);
    if (match) return "Volume adjusted · " + match[1] + " dB";
    return undefined;
  };
})();
