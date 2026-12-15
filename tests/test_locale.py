"""Static copy coverage and browser language switching without reloading."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


STATIC = Path("src/vocal_repairer/static")
JAPANESE = re.compile("[ぁ-ヿ㐀-鿿]")


class Labels(HTMLParser):
    def __init__(self):
        super().__init__()
        self.labels = set()
        self.scripts = []

    def handle_data(self, data):
        if JAPANESE.search(data) and data.strip() != "日本語":
            self.labels.add(data.strip())

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"aria-label", "title", "placeholder", "content"}:
                self.handle_data(value)
        if tag == "script":
            self.scripts.append(dict(attrs)["src"])


class LocaleTests(unittest.TestCase):
    def test_static_labels_and_accessibility_text_have_english_copy(self):
        html = Labels()
        html.feed((STATIC / "index.html").read_text(encoding="utf-8"))
        script = (STATIC / "locale.js").read_text(encoding="utf-8")
        translations, _ = json.JSONDecoder().raw_decode(script.split("const english = ", 1)[1])
        self.assertFalse(html.labels - translations.keys())
        for label in html.labels:
            self.assertTrue(translations[label].strip(), label)
            self.assertNotRegex(translations[label], JAPANESE)
        self.assertLess(html.scripts.index("/locale.js"), html.scripts.index("/app.js"))
        for path in html.scripts:
            self.assertTrue((STATIC / path.lstrip("/")).is_file(), path)

    @unittest.skipUnless(shutil.which("node"), "Node required for language switching")
    def test_live_switch_keeps_user_data_and_uses_saved_preference(self):
        harness = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const prefs = new Map(), events = [], controls = {};
const label = {data:' 新規 '}, title = {value:'元に戻す (Ctrl+Z)'};
const nodes = [label];
const env = {
  window:{VRMessages:(text,lang)=>lang==='en' && text==='動的'?'Dynamic':text},
  navigator:{language:'ja-JP'}, NodeFilter:{SHOW_TEXT:4},
  localStorage:{getItem:k=>prefs.get(k),setItem:(k,v)=>prefs.set(k,v)},
  CustomEvent:class {constructor(type,options){this.type=type;this.detail=options.detail}},
  document:{
    documentElement:{}, dispatchEvent:e=>events.push(e),
    getElementById:id=>controls[id]??={addEventListener(){},setAttribute(){}},
    querySelectorAll:()=>[{getAttributeNode:k=>k==='title'?title:null}],
    createTreeWalker(){let i=0;return {nextNode(){return this.currentNode=nodes[i++];}}}
  }
};
vm.runInNewContext(require('node:fs').readFileSync('src/vocal_repairer/static/locale.js','utf8'),env);
const locale = env.window.VRLocale;
assert.equal(locale.lang,'ja');
const project = {data:'新規'};
nodes.push(project);
locale.setLanguage('en');
assert.equal(env.document.documentElement.lang,'en');
assert.equal(controls.languageSelect.value,'en');
assert.equal(prefs.get('vocal-repairer.language'),'en');
assert.equal(label.data,' New ');
assert.equal(title.value,'Undo (Ctrl+Z)');
assert.equal(project.data,'新規');
assert.equal(locale.t('動的'),'Dynamic');
assert.equal(events[0].type,'vr-language-change');
assert.equal(events[0].detail.lang,'en');
locale.setLanguage('invalid');
assert.equal(events.length,1);
locale.setLanguage('ja');
assert.equal(title.value,'元に戻す (Ctrl+Z)');
assert.equal(label.data,' 新規 ');
"""
        result = subprocess.run([shutil.which("node"), "-"], input=harness, encoding="utf-8",
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(shutil.which("node"), "Node required for message tests")
class MessageTests(unittest.TestCase):
    def test_application_copy_and_user_text(self):
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        labels = {json.loads(value) for value in re.findall(r'\bt\(("(?:[^"\\]|\\.)*")\)', source)}
        self.assertGreater(len(labels), 200)
        script = r"""
const assert = require("node:assert/strict");
global.window = global;
for (const module of ["messages-a", "messages-b", "messages"]) require("./src/vocal_repairer/static/" + module + ".js");
const labels = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
for (const label of labels) {
    assert.equal(VRMessages(label, "ja"), label);
    assert.doesNotMatch(VRMessages(label, "en"), /[ぁ-ヿ㐀-鿿]/u, label);
}
assert.equal(VRMessages("歌声.wav", "en"), "歌声.wav");
assert.equal(VRMessages("歌声.wavを追加しました", "en").includes("歌声.wav"), true);
"""
        result = subprocess.run([shutil.which("node"), "-e", script], input=json.dumps(sorted(labels)),
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_keyboard_selection_reenables_after_last_upload(self):
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        method = source[source.index("  function setBusy("):source.index("  function setConnectionState(")]
        harness = """
const assert=require("node:assert/strict");
const document={body:{classList:{toggle(){}}}};
const state={busyCount:0, project:{tracks:{}}};
const elements={selectAtPlayhead:{disabled:true}};
setBusy(true);
setBusy(true);
state.project.tracks.current_cover={};
setBusy(false);
assert.equal(elements.selectAtPlayhead.disabled,true);
setBusy(false);
assert.equal(elements.selectAtPlayhead.disabled,false);
state.alignmentEditMode=true;
setBusy(true);
setBusy(false);
assert.equal(elements.selectAtPlayhead.disabled,true);
"""
        subprocess.run([shutil.which("node"), "-"], input=method + harness, encoding="utf-8",
                       check=True, timeout=10)
