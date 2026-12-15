(() => {
  "use strict";
  window.VRMessages = (text, language) => language === "en"
    ? (window.VRMessagesA(text) || window.VRMessagesB(text) || text) : text;

  const errors = {
    UNSUPPORTED_AUDIO: "音声形式を確認してください。対応するモノラルの16ビットPCM WAVを選んでください。",
    INVALID_SESSION_TOKEN: "セッションの有効期限が切れました。ページを再読み込みしてください。",
    INVALID_READ_SESSION: "セッションを確認できません。ページを再読み込みしてください。",
    VALIDATION_ERROR: "入力内容と選択範囲を確認してください。",
    PAYLOAD_TOO_LARGE: "ファイルが大きすぎます。短いファイルを選んでください。",
    NOT_FOUND: "プロジェクトまたは音声が見つかりません。",
    CONFLICT: "編集状態が競合しています。最新の状態を確認してください。",
    ADAPTER_UNAVAILABLE: "生成環境を利用できません。手動で候補を読み込めます。",
    INTERNAL_ERROR: "ローカルサーバーでエラーが発生しました。保存状態を確認してください。"
  };
  window.VRApiError = (code, message) => {
    if (window.VRLocale.lang === "en" || /[ぁ-龥]/u.test(message)) return window.VRLocale.t(message);
    return (errors[code] || "操作を完了できませんでした。") + " (" + message + ")";
  };
})();
