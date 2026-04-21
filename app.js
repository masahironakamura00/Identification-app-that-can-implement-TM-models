/* =========================================================
 * TeachableMachine リアルタイム画像識別アプリ
 * - TensorFlow.js でブラウザ推論
 * - 画面1: モデル読込 / 画面2: カメラ判定
 * ========================================================= */

// ---------- 状態 ----------
const state = {
  model: null,
  classLabels: [],
  stream: null,
  running: false,
  inputSize: 224,
  files: {
    json: null,
    bin: null,
    meta: null,
  },
};

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);

const el = {
  screenModel: $('screen-model'),
  screenCamera: $('screen-camera'),
  inputJson: $('model-json'),
  inputBin: $('weights-bin'),
  inputMeta: $('metadata-json'),
  inputLabels: $('labels-input'),
  nameJson: $('name-json'),
  nameBin: $('name-bin'),
  nameMeta: $('name-meta'),
  btnLoad: $('btn-load'),
  btnGotoCamera: $('btn-goto-camera'),
  btnBack: $('btn-back'),
  btnRecord: $('btn-record'),
  loadStatus: $('load-status'),
  video: $('video'),
  capture: $('capture'),
  resultBars: $('result-bars'),
};

// ---------- 画面切替 ----------
function showScreen(id) {
  document.querySelectorAll('.screen').forEach((s) => s.classList.remove('active'));
  $(id).classList.add('active');
}

// ---------- ステータス表示 ----------
function setStatus(msg, type = 'info') {
  el.loadStatus.textContent = msg;
  el.loadStatus.className = `status ${type}`;
}

// ---------- ファイル選択 ----------
function onFileSelect(kind, input, nameEl) {
  input.addEventListener('change', () => {
    const f = input.files[0];
    state.files[kind] = f || null;
    nameEl.textContent = f ? f.name : '未選択';
    updateLoadButton();
  });
}
onFileSelect('json', el.inputJson, el.nameJson);
onFileSelect('bin', el.inputBin, el.nameBin);
onFileSelect('meta', el.inputMeta, el.nameMeta);

function updateLoadButton() {
  el.btnLoad.disabled = !(state.files.json && state.files.bin);
}

// ---------- モデル読込 ----------
el.btnLoad.addEventListener('click', async () => {
  try {
    setStatus('モデル読み込み中...', 'info');
    el.btnLoad.disabled = true;

    // tf.io.browserFiles は [model.json, ...weights] を受け取る
    const ioHandler = tf.io.browserFiles([state.files.json, state.files.bin]);
    state.model = await tf.loadLayersModel(ioHandler);

    // クラスラベルを決定
    state.classLabels = await resolveLabels();

    // 入力サイズをモデルから取得（失敗時は224）
    const shape = state.model.inputs[0].shape; // 例: [null, 224, 224, 3]
    if (shape && shape[1]) state.inputSize = shape[1];

    setStatus(
      `読み込み完了（入力 ${state.inputSize}×${state.inputSize}, クラス数 ${state.classLabels.length}）`,
      'success'
    );
    el.btnGotoCamera.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus(`読み込み失敗: ${err.message}`, 'error');
    el.btnLoad.disabled = false;
  }
});

async function resolveLabels() {
  // 優先度1: metadata.json
  if (state.files.meta) {
    try {
      const text = await state.files.meta.text();
      const meta = JSON.parse(text);
      if (Array.isArray(meta.labels) && meta.labels.length > 0) return meta.labels;
    } catch (e) {
      console.warn('metadata.json のパースに失敗:', e);
    }
  }
  // 優先度2: テキスト入力
  const raw = el.inputLabels.value.trim();
  if (raw) {
    return raw.split(',').map((s) => s.trim()).filter(Boolean);
  }
  // 優先度3: 出力次元数から自動生成
  const outShape = state.model.outputs[0].shape;
  const n = outShape[outShape.length - 1] || 0;
  return Array.from({ length: n }, (_, i) => `Class ${i + 1}`);
}

// ---------- 画面遷移 ----------
el.btnGotoCamera.addEventListener('click', async () => {
  showScreen('screen-camera');
  renderEmptyBars();
  await startCamera();
  state.running = true;
  requestAnimationFrame(predictLoop);
});

el.btnBack.addEventListener('click', () => {
  state.running = false;
  stopCamera();
  showScreen('screen-model');
});

// ---------- カメラ ----------
async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } },
      audio: false,
    });
    el.video.srcObject = state.stream;
    await el.video.play();
  } catch (err) {
    console.error(err);
    alert(`カメラにアクセスできません: ${err.message}`);
    showScreen('screen-model');
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  el.video.srcObject = null;
}

// ---------- 推論ループ ----------
function predictLoop() {
  if (!state.running || !state.model) return;

  if (el.video.readyState >= 2) {
    tf.tidy(() => {
      // videoからテンソル化 → 224x224 → [-1, 1]
      const input = tf.browser
        .fromPixels(el.video)
        .resizeBilinear([state.inputSize, state.inputSize])
        .toFloat()
        .div(127.5)
        .sub(1)
        .expandDims(0);

      const logits = state.model.predict(input);
      const probs = logits.dataSync();
      renderBars(Array.from(probs));
    });
  }

  requestAnimationFrame(predictLoop);
}

// ---------- UI: 確率バー ----------
function renderEmptyBars() {
  el.resultBars.innerHTML = state.classLabels
    .map(
      (label, i) => `
      <div class="bar-item" data-idx="${i}">
        <div class="bar-label">
          <span class="bar-name">${escapeHtml(label)}</span>
          <span class="bar-value">0.0%</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:0%"></div></div>
      </div>`
    )
    .join('');
}

function renderBars(probs) {
  const items = el.resultBars.querySelectorAll('.bar-item');
  let topIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[topIdx]) topIdx = i;
  }
  items.forEach((item, i) => {
    const p = probs[i] ?? 0;
    const pct = (p * 100).toFixed(1);
    item.querySelector('.bar-fill').style.width = `${pct}%`;
    item.querySelector('.bar-value').textContent = `${pct}%`;
    item.classList.toggle('top', i === topIdx);
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

// ---------- 記録（スクリーンショット） ----------
el.btnRecord.addEventListener('click', () => {
  const canvas = el.capture;
  const w = el.video.videoWidth;
  const h = el.video.videoHeight;
  if (!w || !h) return;

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(el.video, 0, 0, w, h);

  // 判定結果を画像下部に描画
  const items = el.resultBars.querySelectorAll('.bar-item');
  const topItem = Array.from(items).find((it) => it.classList.contains('top'));
  if (topItem) {
    const label = topItem.querySelector('.bar-name').textContent;
    const value = topItem.querySelector('.bar-value').textContent;
    const text = `${label}  ${value}`;
    const fontSize = Math.round(h * 0.05);
    ctx.font = `bold ${fontSize}px sans-serif`;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(0, h - fontSize * 1.6, w, fontSize * 1.6);
    ctx.fillStyle = '#fff';
    ctx.fillText(text, fontSize * 0.5, h - fontSize * 0.5);
  }

  const dataUrl = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  const ts = new Date().toISOString().replace(/[:.]/g, '-');
  a.href = dataUrl;
  a.download = `capture_${ts}.png`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
});
