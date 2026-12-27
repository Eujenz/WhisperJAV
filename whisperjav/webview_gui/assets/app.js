'use strict';
const $ = id => document.getElementById(id);
const form = $('settings');
const STATES = { working: '處理中', done: '完成', skipped: '已有字幕，略過', failed: '失敗', stopped: '已停止' };
// The run's own names for its steps, and where each stands among them
const STAGES = { 'Whisper large-v2': '聽寫（1/3）', 'Qwen3-ASR': '補聽（2/3）', 'Translation': '翻譯（3/3）' };

let films = [];      // {path, name, folder, root, state, lines, files, error}
let batch = [];      // the films of the run, in its order
let choices = {};
let outputDir = '';
let running = false, stopping = false, seen = 0, lastError = '';

function add(found) {
  const known = new Set(films.map(film => film.path.toLowerCase()));
  films.push(...found.filter(film => !known.has(film.path.toLowerCase())));
  draw();
  if (!running) say(found.length ? '準備好了' : '沒有找到影片');
}

async function dropped(paths) {  // called by main.py, which alone knows the full paths
  if (!running) add(await pywebview.api.expand(paths));
}

function draw() {
  $('count').textContent = films.length ? `${films.length} 部` : '';
  $('empty').hidden = films.length > 0;
  $('films').replaceChildren(...films.map(row));
  $('start').disabled = !films.length;
}

function row(film) {
  const li = document.createElement('li');
  li.className = film.state || '';
  const name = document.createElement('span');
  name.className = 'name';
  name.textContent = film.name;
  name.title = film.path;
  const state = document.createElement('span');
  state.className = 'state';
  state.textContent = (STATES[film.state] || '') + (film.lines === undefined ? '' : `，${film.lines} 句`);
  const button = document.createElement('button');
  if (film.files) {
    button.textContent = '開啟位置';
    button.onclick = () => pywebview.api.show_file(film.files[0]);
  } else {
    button.textContent = '移除';
    button.disabled = running;
    button.onclick = () => { films = films.filter(other => other !== film); draw(); };
  }
  button.setAttribute('aria-label', `${button.textContent}：${film.name}`);
  li.append(name, state, button);
  if (film.error) {
    const error = document.createElement('span');
    error.className = 'error';
    error.textContent = film.error;
    li.append(error);
  }
  return li;
}

function say(text, bad = false) {
  $('status').textContent = text;
  $('status').classList.toggle('bad', bad);
}

function settings() {
  const data = new FormData(form);
  return {
    mode: data.get('mode'),
    languages: data.getAll('language'),
    output_dir: data.get('place') === 'folder' ? outputDir : '',
    overwrite: data.has('overwrite'),
  };
}

function fit() {  // what the chosen mode and place allow
  const allowed = choices[form.elements.mode.value] || [];
  for (const box of form.querySelectorAll('[name=language]')) {
    box.disabled = running || !allowed.includes(box.value);
    if (!allowed.includes(box.value)) box.checked = false;
  }
  $('en-note').hidden = allowed.includes('en');
  const other = form.elements.place.value === 'folder';
  $('choose-output').hidden = !other;
  $('output-dir').textContent = other ? outputDir || '還沒有選擇' : '';
}

function show(saved) {
  form.elements.mode.value = saved.mode;
  for (const box of form.querySelectorAll('[name=language]')) box.checked = saved.languages.includes(box.value);
  outputDir = saved.output_dir;
  form.elements.place.value = outputDir ? 'folder' : 'beside';
  form.elements.overwrite.checked = saved.overwrite;
  fit();
}

function setRunning(now) {
  running = now;
  $('start').hidden = now;
  $('stop').hidden = !now;
  $('stop').disabled = false;
  $('progress').hidden = !now;
  for (const element of [...form.elements, $('add-files'), $('add-folder'), $('clear')]) element.disabled = now;
  fit();
  draw();
}

async function chooseOutput() {
  outputDir = await pywebview.api.choose_output() || outputDir;
  fit();
}

async function start() {
  const wanted = settings();
  if (!wanted.languages.length) return say('請至少選一種字幕語言', true);
  if (form.elements.place.value === 'folder' && !outputDir) return say('請先選擇存放字幕的資料夾', true);
  batch = films.filter(film => film.state !== 'done');
  if (!batch.length) batch = [...films];
  for (const film of batch) film.state = film.lines = film.files = film.error = undefined;
  $('log').textContent = '';
  seen = 0; lastError = ''; stopping = false;
  setRunning(true);
  $('progress').removeAttribute('value');
  say('正在啟動…');
  if (!await pywebview.api.start(batch, wanted)) { setRunning(false); return say('無法開始', true); }
  follow();
}

function place(index) { return batch.length > 1 ? `第 ${index + 1} / ${batch.length} 部` : ''; }

let current = 0;
function handle(event) {
  if (event.event === 'film') {
    current = event.index;
    Object.assign(batch[current], { state: event.state, lines: event.lines, files: event.files, error: event.error });
    if (event.state === 'working') { $('progress').removeAttribute('value'); say(`${place(current)} 處理中…`); }
    draw();
  } else if (event.event === 'stage') {
    $('progress').value = event.percent;
    say(`${place(current)} ${STAGES[event.stage] || event.stage} ${event.percent}%`);
  } else if (event.event === 'log') {
    if (event.level === 'ERROR') lastError = event.text;
    const log = $('log'), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.append(event.text + '\n');
    if (atEnd) log.scrollTop = log.scrollHeight;
  } else if (event.event === 'end') {
    finish(event.status);
  }
}

function finish(status) {
  for (const film of batch) if (film.state === 'working') film.state = stopping ? 'stopped' : 'failed';
  setRunning(false);
  const count = state => batch.filter(film => film.state === state).length;
  const parts = [[count('done'), '完成'], [count('skipped'), '略過'], [count('failed'), '失敗']]
    .filter(([n]) => n).map(([n, word]) => `${word} ${n} 部`);
  if (stopping) say(['已停止', ...parts].join('，'));
  else if (status === 0) say(parts.join('，'));
  else say([...parts, lastError || `程式意外結束（${status}）`].join('，'), true);
}

async function follow() {
  while (running) {
    const events = await pywebview.api.events(seen);
    seen += events.length;
    events.forEach(handle);
    if (running) await new Promise(done => setTimeout(done, 300));
  }
}

$('add-files').onclick = async () => add(await pywebview.api.choose_files());
$('add-folder').onclick = async () => add(await pywebview.api.choose_folder());
$('clear').onclick = () => { films = []; draw(); };
$('start').onclick = start;
$('stop').onclick = () => { stopping = true; $('stop').disabled = true; say('正在停止…'); pywebview.api.stop(); };
$('choose-output').onclick = chooseOutput;
form.onsubmit = event => event.preventDefault();
form.onchange = async event => {
  fit();
  if (event.target.name === 'place' && event.target.value === 'folder' && !outputDir) await chooseOutput();
};

// Dropping: the page shows where, main.py takes the files
document.addEventListener('dragover', event => { event.preventDefault(); if (!running) $('drop').classList.add('over'); });
document.addEventListener('dragleave', event => { if (!event.relatedTarget) $('drop').classList.remove('over'); });
document.addEventListener('drop', event => { event.preventDefault(); $('drop').classList.remove('over'); });

window.addEventListener('pywebviewready', async () => {
  const state = await pywebview.api.state();
  $('version').textContent = state.version;
  choices = state.choices;
  show(state.settings);
  draw();
});
