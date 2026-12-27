import { frontendSnapshot, groups, loadRuntime, rows } from './runtime_info.js';
import { portraits } from './portraits.js';
import { portraitData, syncPresets } from './service.js';
import {
  ASR_PRESET_OPTIONS,
  CallMedia,
  deviceError,
  getAsrPreset,
  getSeed,
  getSpeakerMode,
  saveDefaults,
  setAsrPreset,
  setSeed,
  setSpeakerMode,
} from './media.js';

export const modal = document.querySelector('#modal');
const paths = {
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 11v5 M12 7.5v.2',
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  focus: 'M7 4h10v16H7z M3 8v8 M21 8v8',
  history: 'M3 4v6h6 M3 10a9 9 0 1 1 1 7 M12 7v5l3 2',
  sync: 'M3 10a9 9 0 0 1 16-4l2 3m0-6v6h-6 M21 14a9 9 0 0 1-16 4l-2-3m0 6v-6h6',
  video: 'M3 6h12v12H3z M15 10l6-4v12l-6-4',
  image: 'M20 12v8H3V4h10 M5 18l5-6 4 4 2-2 M16 5h6m-3-3v6',
  plus: 'M12 4v16 M4 12h16',
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  close: 'M6 6l12 12 M18 6L6 18',
  mic: 'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 11a7 7 0 0 0 14 0 M12 18v4',
  record:
    'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  split: 'M3 5h18v14H3z M12 5v14',
  down: 'M12 3v12m-5-5 5 5 5-5 M4 16v5h16v-5',
  share: 'M14 4h6v6 M20 4l-9 9 M9 6H4v14h14v-5',
  again: 'M3 5v6h6 M3 11a9 9 0 1 1 1 7',
  trash: 'M4 6h16 M8 6V3h8v3 M6 6l1 15h10l1-15',
  more: 'M5 12h.3 M12 12h.3 M19 12h.3',
  devices:
    'M3 7h4m4 0h10M3 17h10m4 0h4 M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  edit: 'M15 5l4 4 M4 20l5-1L21 7l-4-4L5 15z',
  copy: 'M9 9h12v12H9z M15 6V3H3v12h3',
  star: 'M12 3l3 6 6 .8-4.5 4.5 1 6.2L12 17.6l-5.5 2.9 1-6.2L3 9.8 9 9z',
  play: 'M7 3l14 9-14 9z',
};
export const icon = (k) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' +
  paths[k] +
  '"/></svg>';
export { logo } from './logo.js';
export const escape = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[
        c
      ],
  );
export function btn(action, content, cls = '', title = '') {
  const label = title ? `aria-label="${title}" title="${title}"` : '';
  return `<button type="button" data-action="${action}" class="${cls}" ${label}>${content}</button>`;
}
export const thumb = (p, small = false) =>
  `<img alt="${escape(p.name)}" decoding="async" data-portrait="${escape(p.image)}"${
    p.thumbnail ? ` data-thumbnail="${escape(p.thumbnail)}"${small ? ' data-small' : ''}` : ''
  }>`;

export async function syncGallery(button, people, selected) {
  if (button.disabled) return;
  button.disabled = true;
  button.lastChild.textContent = '同步中';
  try {
    const { presets, message } = await syncPresets();
    const next = presets.concat(people.filter((p) => !p.setup));
    const index = next.findIndex((p) => p.id === people[selected]?.id);
    return {
      people: next,
      selected: index >= 0 ? index : Math.min(selected, next.length - 1),
      message,
    };
  } finally {
    button.disabled = false;
    button.lastChild.textContent = '同步';
  }
}

let toastTimer;
export function notice(msg) {
  const el = document.querySelector('#notice');
  (modal.open ? modal : document.body).append(el);
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

export function dialog(html) {
  document.body.append(document.querySelector('#notice'));
  modal.innerHTML =
    html + btn('dismiss', icon('close'), 'modalClose circle', '关闭');
  if (!modal.open) modal.showModal();
  portraits.show(...modal.querySelectorAll('img[data-portrait]'));
}
export const meter =
  '<span class="meter" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>';

function formatLevel(value) {
  const clamped = Math.max(0, Math.min(1, Number(value) || 0));
  return String(Math.round(clamped * 200) / 200);
}

export function showLevels(mic, role) {
  const micLevel = formatLevel(mic);
  const roleLevel = formatLevel(role);
  for (const el of document.querySelectorAll('.meter')) {
    const next = el.closest?.('#role') ? roleLevel : micLevel;
    if (el.dataset.level === next) continue;
    el.dataset.level = next;
    el.style.setProperty('--level', next);
  }
}

export async function devicesDialog(call, speakerAvailable = false) {
  if (!call) showLevels(0, 0);
  const media =
    call?.media ??
    new CallMedia((message) => {
      modal.close();
      notice(message);
    });
  const speakerHints = {
    enroll:
      '开始后请单独说话 5 秒，至少说满 2 秒。注册音频仅用于本次通话，不保存。',
    auto: '开场请主讲人先说约 5 秒。锁定前其他人的语音也会送入识别。',
    raw: '使用原始收音，不校验主讲人声纹。',
  };
  const asrHints = Object.fromEntries(
    ASR_PRESET_OPTIONS.map(({ id, hint }) => [id, hint]),
  );
  const asrOptions = ASR_PRESET_OPTIONS.map(
    ({ id, label }) => `<option value="${escape(id)}">${escape(label)}</option>`,
  ).join('');
  const asrHtml = `<div class="speakerGateBox">
        <label>ASR 策略
          <select id="studioAsrPreset" ${call ? 'disabled' : ''}>
            ${asrOptions}
          </select>
        </label>
        <small id="studioAsrHint"></small>
      </div>`;
  const speakerHtml = speakerAvailable
    ? `<div class="speakerGateBox">
        <label>实时收音模式（CAM++）
          <select id="studioSpeakerMode" ${call ? 'disabled' : ''}>
            <option value="enroll">CAM++ · 预注册</option>
            <option value="auto">CAM++ · 免注册</option>
            <option value="raw">原始收音</option>
          </select>
        </label>
        <small id="studioSpeakerHint"></small>
      </div>`
    : '';
  dialog(`<section class="devices">
    <h2>音视频设置</h2>
    <div class="deviceColumns">
      <div>
        <div class="preview"><video autoplay playsinline muted></video>
          <span>${call ? '通话继续中' : '本机预览 · 不上传'}</span>
        </div>
        <p role="status">正在获取设备权限…</p>
        <fieldset disabled>
          <label>摄像头<select name="video"></select></label>
          <label>麦克风 ${meter}<select name="audio"></select></label>
          <label class="volume">通话音量<input type="range" min="0" max="100"><output></output></label>
          <label class="mirrorOption"><input type="checkbox" name="mirror">镜像预览<small>仅影响本机显示</small></label>
        </fieldset>
      </div>
      <div>
        <fieldset class="processing" disabled>
          <label class="mirrorOption"><input type="checkbox" name="noiseSuppression">浏览器降噪（noiseSuppression）<small>需要原始麦克风声音时可关闭</small></label>
          <label class="mirrorOption"><input type="checkbox" name="echoCancellation">回声消除（echoCancellation）<small>戴耳机追求原声时可关闭</small></label>
          <label class="mirrorOption"><input type="checkbox" name="autoGainControl">自动增益（autoGainControl）<small>需要固定增益时可关闭</small></label>
        </fieldset>
        <div class="speakerGateBox">
          <label class="mirrorOption"><input type="checkbox" name="gateEnabled">静音门限</label>
          <small id="gateHint">关闭时不在浏览器端拦截静音</small>
          <div id="gateControls" hidden>
            <label class="volume">门限 (dBFS)<input name="gateDb" type="range" min="-80" max="0" step="any"><output></output></label>
            <small id="inputLevel"></small>
          </div>
        </div>
        ${speakerHtml}
        ${asrHtml}
        <div class="speakerGateBox">
          <label for="studioSeed">生成种子（Seed）</label>
          <div class="seedControls">
            <input id="studioSeed" name="seed" type="number" min="0" max="4294967295" step="1" inputmode="numeric">
            <button type="button" name="randomSeed">随机</button>
          </div>
          ${call ? '<small>通话中已冻结，挂断后可修改</small>' : ''}
        </div>
      </div>
    </div>
    <div class="deviceActions">
      <button type="button" name="saveDefaults" title="将当前设置应用于全站新用户">设为默认</button>
      <button type="button" name="restoreDefaults" disabled>恢复默认</button>
      ${btn('dismiss', '完成', 'primary')}
    </div>
  </section>`);
  const panel = modal.querySelector('.devices');
  const speakerSelect = panel.querySelector('#studioSpeakerMode');
  const speakerHint = panel.querySelector('#studioSpeakerHint');
  const asrSelect = panel.querySelector('#studioAsrPreset');
  const asrHint = panel.querySelector('#studioAsrHint');
  const gate = panel.querySelector('[name=gateEnabled]');
  const gateControls = panel.querySelector('#gateControls');
  const threshold = panel.querySelector('[name=gateDb]');
  const level = panel.querySelector('#inputLevel');
  const video = panel.querySelector('video');
  const message = panel.querySelector('p');
  const controls = panel.querySelector('fieldset');
  const processing = panel.querySelector('.processing');
  const slider = controls.querySelector('[type=range]');
  const mirror = controls.querySelector('[name=mirror]');
  const output = controls.querySelector('output');
  const save = panel.querySelector('[name=saveDefaults]');
  const restore = panel.querySelector('[name=restoreDefaults]');

  const seed = panel.querySelector('#studioSeed');
  const randomSeed = panel.querySelector('[name=randomSeed]');
  seed.disabled = randomSeed.disabled = Boolean(call);

  function commitSeed() {
    if (!call) seed.value = setSeed(seed.valueAsNumber);
  }
  if (!call) {
    seed.oninput = () => setSeed(seed.valueAsNumber);
    seed.onblur = seed.onchange = commitSeed;
    randomSeed.onclick = () => {
      const next = globalThis.crypto?.getRandomValues?.(new Uint32Array(1))[0]
        ?? Math.floor(Math.random() * 4294967296);
      seed.value = setSeed(next);
    };
  }

  function syncVideo() {
    if (modal.open && panel.isConnected && video.srcObject !== media.video.srcObject)
      video.srcObject = media.video.srcObject;
    video.classList.toggle('mirror', media.mirror);
  }
  function showLevel() {
    if (gateControls.hidden) return;
    const db = call && !call.state.mic ? -Infinity : media.inputDb;
    level.textContent = '输入 ' + (Number.isFinite(db) ? db.toFixed(1) : '−∞') + ' dBFS';
  }
  function syncGate() {
    gate.checked = media.gateEnabled;
    gateControls.hidden = !gate.checked;
    panel.querySelector('#gateHint').hidden = gate.checked;
    threshold.value = media.gateDb;
    gateControls.querySelector('output').textContent = media.gateDb;
    showLevel();
  }
  function syncSpeaker() {
    if (!speakerSelect) return;
    speakerSelect.value = getSpeakerMode();
    speakerHint.textContent = speakerHints[speakerSelect.value] +
      (call ? '（模式更改将在下次通话生效）' : '');
  }
  function syncAsrPreset() {
    if (!asrSelect) return;
    asrSelect.value = getAsrPreset();
    asrHint.textContent = (asrHints[asrSelect.value] ?? '') +
      (call ? '（配置更改将在下次通话生效）' : '');
  }
  function syncSettings() {
    seed.value = call?.seed ?? getSeed();
    mirror.checked = media.mirror;
    slider.value = Math.round(media.volume * 100);
    output.textContent = slider.value + '%';
    for (const box of processing.querySelectorAll('input')) box.checked = media[box.name];
    syncVideo();
    syncGate();
    syncSpeaker();
    syncAsrPreset();
  }
  syncSettings();
  const levelTimer = setInterval(showLevel, 200);
  gate.onchange = () => {
    media.setGateEnabled(gate.checked);
    syncGate();
  };
  threshold.oninput = () => {
    media.setGateDb(Math.round(threshold.valueAsNumber));
    syncGate();
  };
  if (speakerSelect) {
    speakerSelect.onchange = () => {
      setSpeakerMode(speakerSelect.value);
      syncSpeaker();
    };
  }
  if (asrSelect) {
    asrSelect.onchange = () => {
      setAsrPreset(asrSelect.value);
      syncAsrPreset();
    };
  }
  mirror.onchange = () => {
    media.setMirror(mirror.checked);
    syncVideo();
  };
  slider.oninput = () => {
    media.setVolume(slider.valueAsNumber / 100);
    output.textContent = slider.value + '%';
  };
  async function update(action, success) {
    panel.inert = true;
    try {
      await action();
      if (success && modal.open && panel.isConnected) notice(success);
    } catch (err) {
      if (modal.open && panel.isConnected) notice(deviceError(err));
    } finally {
      panel.inert = false;
      syncSettings();
      if (!media.closed && modal.open && panel.isConnected) refresh();
    }
  }
  save.onclick = () => {
    commitSeed();
    return update(saveDefaults, '已设为默认');
  };
  restore.onclick = () => update(() => media.restoreDefaults(), '已恢复默认');
  controls.onchange = ({ target }) => {
    if (target.tagName === 'SELECT')
      update(() => media.select(target.name, target.value));
  };
  processing.onchange = ({ target }) =>
    update(() => media.setAudioProcessing(target.name, target.checked));

  async function list() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    for (const select of controls.querySelectorAll('select')) {
      const current = media.tracks[select.name].getSettings().deviceId;
      const choices = devices.filter((d) => d.kind === select.name + 'input');
      select.replaceChildren(
        ...choices.map(
          (d, i) =>
            new Option(
              d.label || '设备 ' + (i + 1),
              d.deviceId,
              false,
              d.deviceId === current,
            ),
        ),
      );
    }
  }
  function cleanup() {
    clearInterval(levelTimer);
    navigator.mediaDevices?.removeEventListener('devicechange', refresh);
    window.removeEventListener('pagehide', cleanup);
    video.srcObject = null;
    if (!call) media.close();
  }
  function refresh() {
    list().catch(() => (message.textContent = '暂时无法读取设备列表'));
  }
  modal.addEventListener('close', cleanup, { once: true });
  window.addEventListener('pagehide', cleanup);
  try {
    if (!call) {
      await media.open();
      if (media.closed) return;
      media.meters(showLevels);
    }
    syncVideo();
    await list();
    if (media.closed || !modal.open || !panel.isConnected) return;
    navigator.mediaDevices.addEventListener('devicechange', refresh);
    syncSettings();
    message.textContent = '';
    controls.disabled = processing.disabled = false;
  } catch (err) {
    if (!call) media.close();
    message.textContent = deviceError(err);
  } finally {
    restore.disabled = false;
  }
}

export function roleEditor(person, example, save) {
  let upload = person?.image;
  const vibes = ['温柔陪伴', '幽默损友', '学霸导师', '脑洞搭档']
    .map((name, i) =>
      btn(
        'vibe:' + name,
        name,
        (person ? person.vibe === name : !i) ? 'on' : '',
      ),
    )
    .join('');
  const title = person?.id ? '编辑角色' : person ? '复制角色' : '传图新建角色';
  dialog(`
    <h2>${title}<small>${person ? '保存在此浏览器中，不影响过去的回放' : '通话时会上传照片和音视频，能访问网关的人均可查看录像'}</small></h2>
    <form id="creator">
      <label class="drop">
        <input ${person ? '' : 'required'} type="file" accept="image/*" name="photo">
        ${person ? thumb(person) : ''}
        <span class="uploadIcon" aria-hidden="true">
          ${thumb(example, true)}<span>${icon('plus')}</span>
        </span>
        <b>上传一张照片</b><small>支持真人、二次元或萌宠照片</small>
        <span class="replace">${icon('image')} 更换照片</span>
      </label>
      <div class="fields">
        <label>名字（选填）<small id="count"></small>
          <input name="name" maxlength="12" placeholder="给 TA 起个好听的名字">
        </label>
        <label>聊天氛围（选填）</label>
        <div class="chips">${vibes}</div>
        <textarea name="intro" maxlength="160" aria-label="角色设定"
          placeholder="用大白话简单聊聊 TA 的性格和口吻即可，留空也能直接上传照片开聊"></textarea>
        <div class="saveActions">
          ${person ? '' : '<button value="save">仅保存</button>'}
          <button value="start" class="primary">${person ? '保存角色' : icon('video') + '创建并开始面对面'}</button>
        </div>
      </div>
    </form>`);
  const form = modal.querySelector('form');
  const { name, intro, photo } = form.elements;
  name.value = person?.name || '';
  intro.value = person && person.intro !== person.vibe ? person.intro : '';
  name.oninput = () =>
    (form.querySelector('#count').textContent = name.value.length + ' / 12');
  name.oninput();
  let version = 0;
  photo.onchange = async () => {
    const file = photo.files[0];
    if (!file) return;
    const seq = ++version;
    const url = URL.createObjectURL(file);
    const img = new Image();
    try {
      form.querySelector('.saveActions').inert = true;
      img.src = url;
      await img.decode();
      if (seq !== version) return;
      // Store a bounded portrait instead of duplicating full camera photos in each replay.
      upload = portraitData(img, 'image/webp');
      img.src = upload;
      form.querySelector('.drop > img')?.remove();
      form.querySelector('.drop').prepend(img);
      photo.required = false;
    } catch {
      if (seq === version) {
        photo.value = '';
        notice('图片无法读取，请重新选择');
      }
    } finally {
      URL.revokeObjectURL(url);
      if (seq === version) form.querySelector('.saveActions').inert = false;
    }
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (form.inert || !upload || form.querySelector('.saveActions').inert)
      return;
    const vibe = form.querySelector('.chips .on').textContent;
    form.inert = true;
    try {
      await save(
        {
          id: person?.id || crypto.randomUUID(),
          name: name.value.trim() || '我的角色',
          image: upload,
          intro: intro.value.trim() || vibe,
          vibe,
        },
        !person && e.submitter?.value === 'start',
      );
    } catch {
      notice('角色保存失败，请重试');
    } finally {
      form.inert = false;
    }
  };
}

function runtimeSummary(service) {
  const { commit, record_id, release_name, pod_ip, web_port, ready, busy } = service;
  const status = busy ? '忙碌' : ready ? '就绪' : '未就绪';
  return `<div class="runtimeSummary">
    <div title="${escape(commit ?? '')}"><small>Commit</small>${escape(commit?.slice(0, 7) || '—')}</div>
    <div><small>任务 ID</small>${escape(record_id ?? '—')}</div>
    <div><small>发布名</small>${escape(release_name ?? '—')}</div>
    <div><small>Pod IP · 端口</small>${escape(pod_ip ?? '—')}:${escape(web_port ?? '—')}</div>
    <div><small>服务状态</small><span class="${ready && !busy ? 'available' : 'pending'}">${status}</span></div>
  </div>`;
}

function runtimeGroup(name, data) {
  const values = rows(name, data).map(({ label, value, title, override }) =>
    `<div><dt>${escape(label)}${override ? '<small>本机覆盖</small>' : ''}</dt>
      <dd${title ? ` title="${escape(title)}"` : ''}>${escape(value)}</dd></div>`,
  );
  const defaults = name === 'frontend'
    ? `<small>${data.overrides.length ? '音视频设置有本机覆盖' : '音视频设置与全站默认一致'}</small>`
    : '';
  return `<section><h3>${groups[name][0]}${defaults}</h3><dl>${values.join('')}</dl></section>`;
}

export function runtimeDialog(current) {
  dialog(`<section class="runtimeInfo">
    <h2>运行参数</h2>
    <div class="runtimeBody" tabindex="0"></div>
    <div class="deviceActions">
      <button type="button" name="refresh">${icon('sync')}刷新</button>
      <button type="button" name="json" aria-expanded="false">展开 JSON</button>
      <button type="button" name="copy">${icon('copy')}复制 JSON</button>
      <button type="button" data-action="dismiss" class="primary" autofocus>关闭</button>
    </div>
  </section>`);
  const panel = modal.querySelector('.runtimeInfo');
  const body = panel.querySelector('.runtimeBody');
  const refresh = panel.querySelector('[name=refresh]');
  const toggle = panel.querySelector('[name=json]');
  const copy = panel.querySelector('[name=copy]');
  let json, scroll = 0;

  function expand(open) {
    toggle.setAttribute('aria-expanded', String(open));
    toggle.textContent = open ? '收起 JSON' : '展开 JSON';
    if (open) scroll = body.scrollTop;
    body.querySelector('.runtimeGroups').hidden = open;
    body.querySelector('pre').hidden = !open;
    body.scrollTop = open ? 0 : scroll;
  }
  toggle.onclick = () => expand(toggle.getAttribute('aria-expanded') !== 'true');
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(json);
      notice('已复制运行参数 JSON');
    } catch {
      notice('无法访问剪贴板，请展开 JSON 手动复制');
    }
  };
  refresh.onclick = async () => {
    refresh.disabled = copy.disabled = toggle.disabled = true;
    body.innerHTML = '<p role="status">正在读取运行参数…</p>';
    const { data, message } = await loadRuntime(frontendSnapshot(current()));
    if (!panel.isConnected || !modal.open) return;
    json = JSON.stringify(data, null, 2);
    const summary = message ? `<p role="status">${message}</p>` : runtimeSummary(data.service);
    body.innerHTML = `<div class="runtimeGroups">${summary}${Object.entries(data)
      .map(([name, group]) => runtimeGroup(name, group)).join('')}</div><pre hidden></pre>`;
    body.querySelector('pre').textContent = json;
    scroll = 0;
    expand(toggle.getAttribute('aria-expanded') === 'true');
    refresh.disabled = copy.disabled = toggle.disabled = false;
  };
  refresh.click();
}
