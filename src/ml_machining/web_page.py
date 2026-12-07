"""The web page served at / by the wear API: upload a cut, see the result.

Plain HTML, CSS and JavaScript in one string, with no external libraries, so
it works offline and inside Docker. The page sends the file to /predict (the
same endpoint the assistant uses) and draws the answer; it does no
calculation of its own beyond comparing the interval with the wear limit.
"""

PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tool wear check</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #ffffff; --text: #1c2430; --muted: #5d6b7c;
    --line: #d9dee5; --accent: #2563eb; --band: #93c5fd;
    --ok: #15803d; --ok-bg: #dcfce7; --warn: #b45309; --warn-bg: #fef3c7;
    --bad: #b91c1c; --bad-bg: #fee2e2;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #11161d; --card: #1a212b; --text: #e6ebf1; --muted: #9aa7b6;
      --line: #2c3644; --accent: #60a5fa; --band: #1e3a8a;
      --ok: #4ade80; --ok-bg: #14301f; --warn: #fbbf24; --warn-bg: #3a2c0b;
      --bad: #f87171; --bad-bg: #3b1515;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 720px; margin: 0 auto; padding: 32px 16px 48px; }
  h1 { font-size: 1.6rem; margin: 0 0 4px; }
  .lead { color: var(--muted); margin: 0 0 24px; }
  .card { background: var(--card); border: 1px solid var(--line);
          border-radius: 12px; padding: 20px; margin-bottom: 16px; }
  #drop { border: 2px dashed var(--line); border-radius: 10px; padding: 28px;
          text-align: center; cursor: pointer; transition: border-color .15s; }
  #drop.over, #drop:hover { border-color: var(--accent); }
  #drop strong { color: var(--accent); }
  #file { display: none; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 16px; }
  label.limit { color: var(--muted); font-size: .95rem; }
  input[type=number] { width: 90px; padding: 6px 8px; border-radius: 6px;
                       border: 1px solid var(--line); background: var(--bg); color: var(--text); }
  button { background: var(--accent); color: #fff; border: 0; border-radius: 8px;
           padding: 10px 18px; font-size: 1rem; cursor: pointer; margin-left: auto; }
  button:disabled { opacity: .5; cursor: default; }
  .hidden { display: none; }
  .big { font-size: 2.6rem; font-weight: 700; line-height: 1.1; }
  .big small { font-size: 1rem; font-weight: 400; color: var(--muted); }
  .range { color: var(--muted); margin-top: 2px; }
  .verdict { display: inline-block; padding: 6px 12px; border-radius: 999px;
             font-weight: 600; margin: 16px 0 6px; }
  .verdict.ok { color: var(--ok); background: var(--ok-bg); }
  .verdict.warn { color: var(--warn); background: var(--warn-bg); }
  .verdict.bad { color: var(--bad); background: var(--bad-bg); }
  .gauge { margin: 22px 0 4px; }
  .gauge svg { width: 100%; height: 70px; display: block; overflow: visible; }
  .note, .footer { color: var(--muted); font-size: .9rem; }
  .error { color: var(--bad); }
  .sample { margin: 12px 0 0; }
  code { font-size: .85em; background: var(--bg); padding: 1px 4px; border-radius: 4px; }
  a { color: var(--accent); }
</style>
</head>
<body>
<main>
  <h1>Tool wear check</h1>
  <p class="lead">Upload the signals from one cut to estimate the end mill's current
  flank wear, with a 90% interval.</p>

  <div class="card">
    <div id="drop" tabindex="0" role="button" aria-label="Choose a CSV file">
      <div id="drop-text"><strong>Choose a CSV file</strong> or drag it here</div>
      <div class="note">Columns F_x, F_y, F_z, M_z, A_x, A_y, A_z, at least 1,024 rows</div>
    </div>
    <p class="note sample">No file to hand? Download a real cut from the
    <a href="https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89"
    target="_blank" rel="noopener">HMoTP dataset authors' Google Drive</a>:
    for example <code>CuttingSignalsT02/T02_100.csv</code> (a worn tool, about 2 MB)
    or <code>CuttingSignalsT01/T01_010.csv</code> (a nearly new one).</p>
    <input id="file" type="file" accept=".csv,text/csv">
    <div class="row">
      <label class="limit" for="limit">Wear limit (µm)</label>
      <input id="limit" type="number" value="300" min="1" step="10">
      <button id="go" disabled>Estimate wear</button>
    </div>
  </div>

  <div id="result" class="card hidden" aria-live="polite">
    <div class="big"><span id="wear"></span> <small>µm estimated flank wear</small></div>
    <div class="range">90% interval: <span id="low"></span> to <span id="high"></span> µm</div>
    <div class="gauge"><svg id="gauge" role="img" aria-label="Wear gauge"></svg></div>
    <div id="verdict" class="verdict"></div>
    <div id="explain"></div>
    <p id="note" class="note"></p>
  </div>

  <div id="error" class="card error hidden" role="alert"></div>

  <p class="footer">This is an estimate of current wear for one cut, not a forecast. The model
  was calibrated on 3 tools from one published milling study, so on other machines,
  sensors or materials it needs recalibrating first. Developers: see the
  <a href="/docs">API docs</a>. Code, method and full report on
  <a href="https://github.com/MichaelForsyth2000/ML-machining-prediction" target="_blank" rel="noopener">GitHub</a>.
  Data: Wang et al., <i>Robotics and Computer-Integrated Manufacturing</i> 88 (2024) 102723.</p>
</main>

<script>
const $ = (id) => document.getElementById(id);
let chosen = null;

function pick(file) {
  chosen = file;
  $("drop-text").innerHTML = file ? "<strong>" + file.name.replace(/</g, "&lt;") +
    "</strong> selected" : "<strong>Choose a CSV file</strong> or drag it here";
  $("go").disabled = !file;
}
$("drop").onclick = () => $("file").click();
$("drop").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") $("file").click(); };
$("file").onchange = () => pick($("file").files[0]);
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => {
  e.preventDefault(); $("drop").classList.remove("over");
  if (e.dataTransfer.files.length) pick(e.dataTransfer.files[0]);
};

function verdict(r, limit) {
  if (r.upper_um < limit) return ["ok", "Within the limit",
    "The whole interval is below the " + limit + " µm limit."];
  if (r.lower_um > limit) return ["bad", "Replace the tool",
    "Even the low end of the interval is above the " + limit + " µm limit."];
  return ["warn", "Uncertain: inspect the tool",
    "The interval includes the " + limit + " µm limit, so the model can't say which side the tool is on."];
}

function drawGauge(r, limit) {
  const svg = $("gauge"), W = svg.clientWidth || 600, top = 18, h = 18;
  const max = Math.max(limit * 1.3, r.upper_um * 1.1);
  const x = (v) => (v / max) * W;
  const css = getComputedStyle(document.documentElement);
  const c = (name) => css.getPropertyValue(name).trim();
  const ticks = [];
  const raw = max / 4, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].find((m) => m * mag >= raw) * mag;
  for (let v = 0; v <= max; v += step) {
    ticks.push('<line x1="' + x(v) + '" x2="' + x(v) + '" y1="' + (top + h) + '" y2="' + (top + h + 5) +
      '" stroke="' + c("--muted") + '"/><text x="' + x(v) + '" y="' + (top + h + 19) +
      '" font-size="12" text-anchor="middle" fill="' + c("--muted") + '">' + v + '</text>');
  }
  svg.innerHTML =
    '<rect x="0" y="' + top + '" width="' + W + '" height="' + h + '" rx="4" fill="' + c("--line") + '"/>' +
    '<rect x="' + x(r.lower_um) + '" y="' + top + '" width="' + (x(r.upper_um) - x(r.lower_um)) +
      '" height="' + h + '" rx="4" fill="' + c("--band") + '"/>' +
    '<line x1="' + x(r.wear_um) + '" x2="' + x(r.wear_um) + '" y1="' + (top - 4) + '" y2="' + (top + h + 4) +
      '" stroke="' + c("--accent") + '" stroke-width="3"/>' +
    '<line x1="' + x(limit) + '" x2="' + x(limit) + '" y1="' + (top - 10) + '" y2="' + (top + h + 4) +
      '" stroke="' + c("--bad") + '" stroke-width="2" stroke-dasharray="4 3"/>' +
    '<text x="' + x(limit) + '" y="' + (top - 13) + '" font-size="12" text-anchor="middle" fill="' +
      c("--bad") + '">limit ' + limit + '</text>' + ticks.join("");
}

let last = null;
function show(r) {
  last = r;
  const limit = Number($("limit").value) || 300;
  $("wear").textContent = r.wear_um;
  $("low").textContent = r.lower_um;
  $("high").textContent = r.upper_um;
  const [cls, label, why] = verdict(r, limit);
  $("verdict").className = "verdict " + cls;
  $("verdict").textContent = label;
  $("explain").textContent = why;
  $("note").textContent = r.note;
  $("result").classList.remove("hidden");
  drawGauge(r, limit);
}
$("limit").oninput = () => { if (last) show(last); };
window.onresize = () => { if (last) show(last); };

$("go").onclick = async () => {
  $("go").disabled = true; $("go").textContent = "Estimating...";
  $("error").classList.add("hidden");
  try {
    const body = new FormData();
    body.append("file", chosen);
    const res = await fetch("/predict", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The file was rejected.");
    show(data);
  } catch (err) {
    $("result").classList.add("hidden");
    $("error").textContent = "Couldn't estimate wear: " + err.message;
    $("error").classList.remove("hidden");
  } finally {
    $("go").disabled = false; $("go").textContent = "Estimate wear";
  }
};
</script>
</body>
</html>
"""
