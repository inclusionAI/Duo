import './style.css';
import {
  loadPresets,
  library,
  trackNames,
  status,
  prepareReplay,
  waitForRecording,
  clipUrl,
  getClip,
  downloadPackage,
} from './service.js';
import { LiveCall } from './live.js';

import {
  icon,
  logo,
  btn,
  thumb,
  escape,
  modal,
  notice,
  dialog,
  roleEditor,
  devicesDialog,
  meter,
  showLevels,
} from './ui.js';

const app = document.querySelector('#app');
const clock = (s) =>
  [Math.floor(s / 60), Math.floor(s % 60)]
    .map((x) => String(x).padStart(2, '0'))
    .join(':');
const size = (b) =>
  b < 1048576
    ? (b / 1024).toFixed(0) + ' KB'
    : (b / 1048576).toFixed(1) + ' MB';
function segment(labels, actions, current) {
  const buttons = labels.map((label, i) =>
    btn(actions[i], label, current === i ? 'on' : ''),
  );
  return `<nav class="seg">${buttons.join('')}</nav>`;
}

const modes = ['原画沉浸', '双人分屏', '输出小窗'],
  views = ['双人同框', '仅角色原画', '仅我的画面'];
let people = [],
  calls = [],
  selected = 0,
  view = 'focus',
  page = 'home',
  session = null,
  layout = 1,
  record = null,
  track = 0,
  pendingReplay,
  tick = 0,
  busy = false;

function header(center, right, left = logo) {
  return `<header><div>${left}</div>${center}<aside>${right}</aside></header>`;
}

function go(html, cls) {
  page = cls;
  app.className = cls;
  app.innerHTML = html;
  window.scrollTo(0, 0);
}
const plus = () => btn('new', icon('plus'), 'square', '传图新建角色');
function manageButton(i) {
  return !people[i].setup
    ? btn('manage:' + i, icon('more'), 'manage circle', '管理角色')
    : '';
}

function home() {
  pendingReplay?.abort();
  const head = header(
    segment(
      [icon('focus') + '聚焦', icon('grid') + '宫格'],
      ['focus', 'grid'],
      view === 'focus' ? 0 : 1,
    ),
    btn('devices', icon('devices'), 'circle', '音视频设置与本机预览') +
      btn('history', icon('history') + '回放'),
  );
  if (view === 'grid') renderGrid(head);
  else renderFocus(head);
  updateBadges();
  app
    .querySelector('.rail .chosen')
    ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

const consent =
  '<small class="consent">开聊后音视频将上传并自动录制，能访问网关的人均可查看录像</small>';
const badge =
  '<span class="badge"><i></i><span class="homeStatus"></span></span>';
function renderFocus(head) {
  const old = app.querySelector('.deck .pos2 img')?.alt;
  const previousBackground = app
    .querySelector('.backdrop')
    ?.style.getPropertyValue('--back');
  const p = people[selected];
  const actions =
    btn('start', icon('video') + '开始面对面', 'primary') +
    btn('new', icon('image') + '传图新建角色');
  // A gateway may provide only one or two presets. Never repeat a card.
  const radius = Math.min(2, Math.floor((people.length - 1) / 2));
  const arrows =
    people.length > 1
      ? btn('prev', icon('left'), 'arrow prev', '上一个角色') +
        btn('next', icon('right'), 'arrow next', '下一个角色')
      : '';
  const cards = [-2, -1, 0, 1, 2]
    .filter((d) => Math.abs(d) <= radius)
    .map((d) => {
      const i = (selected + d + people.length) % people.length;
      const person = people[i];
      const name = escape(person.name);
      return `<button data-action="card:${i}" aria-label="${name}" class="portrait pos${d + 2}">
        ${thumb(person)}${d ? `<b>${name}</b>` : badge}
      </button>`;
    })
    .join('');
  const thumbnails = people
    .map((person, i) =>
      btn(
        'pick:' + i,
        thumb(person),
        i === selected ? 'chosen' : '',
        escape(person.name),
      ),
    )
    .join('');
  go(
    `<div class="backdrop" aria-hidden="true"></div>
    ${head}
    <section class="focusArea">
      <div class="deck">${cards}${manageButton(selected)}${arrows}</div>
      <div class="bio">
        <h1>${escape(p.name)}</h1><p>${escape(p.intro)}</p>
        ${consent}
        <div class="actions">${actions}</div>
      </div>
    </section>
    <div class="rail">${plus()}<span class="divider"></span>${thumbnails}</div>`,
    'home focus',
  );
  const backdrop = app.querySelector('.backdrop');
  const imageURL = new URL(p.image, document.baseURI).href;
  const background = 'url(' + JSON.stringify(imageURL) + ')';
  backdrop.style.setProperty('--back', background);
  if (previousBackground && previousBackground !== background) {
    backdrop.style.setProperty('--previous', previousBackground);
    backdrop.classList.add('crossfade');
  }
  if (
    old &&
    old !== p.name &&
    !matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    const direction =
      people[(selected + people.length - 1) % people.length].name === old
        ? 1
        : -1;
    app.querySelectorAll('.deck .portrait').forEach((card) =>
      card.animate(
        [
          { translate: direction * 24 + 'px 0', opacity: 0.7 },
          { translate: '0 0', opacity: 1 },
        ],
        { duration: 230, easing: 'ease-out' },
      ),
    );
  }
}

function renderGrid(head) {
  const add = btn(
    'new',
    `
    <span>${icon('image')}</span><b>传图新建角色</b>
    <small>上传一张照片即可开聊</small>`,
    'newTile',
  );
  const tiles = people
    .map(
      (p, i) => `
    <article tabindex="0" data-card="${i}" class="tile ${i === selected ? 'active' : ''}">
      ${thumb(p)}${badge}${manageButton(i)}
      <div>
        <h2>${escape(p.name)}</h2><p>${escape(p.intro)}</p>
        ${btn('talk:' + i, icon('video') + '开始面对面', 'primary')}
      </div>
    </article>`,
    )
    .join('');
  go(
    `${head}${consent}<section class="tiles">${add}${tiles}</section>`,
    'home grid',
  );
}
function manageRole(i) {
  const p = people[i];
  if (!p || p.setup) return;
  dialog(`<section class="manageList">
    <div class="identity">${thumb(p)}<div><h2>${escape(p.name)}</h2><small>我的角色 · ${escape(p.vibe)}</small></div></div>
    ${btn('edit:' + i, icon('edit') + '编辑角色')}
    ${btn('copy:' + i, icon('copy') + '复制角色')}
    ${btn('default:' + i, icon('star') + (library.defaultId() === p.id ? '取消默认角色' : '设为默认角色'))}
    ${btn('remove:' + i, icon('trash') + '删除角色', 'danger')}
  </section>`);
}

async function saveRole(p, talk) {
  await library.savePersona(p);
  const index = people.findIndex((item) => item.id === p.id);
  selected = index < 0 ? people.length : index;
  people[selected] = p;
  modal.close();
  home();
  if (view === 'grid')
    app.querySelector('.tile.active')?.scrollIntoView({ block: 'nearest' });
  if (talk) start();
  else notice('角色已保存');
}

let captionsEnabled = true;
try {
  captionsEnabled = localStorage.getItem('duo.captions') !== 'off';
} catch {
  // Browsers with storage disabled keep the preference for this page only.
}
const captionTimers = new Map();

function clearCaptions() {
  for (const [line, timer] of captionTimers) {
    clearTimeout(timer);
    line.textContent = '';
    line.classList.remove('visible', 'active');
  }
  captionTimers.clear();
}

function showCaption(side, text) {
  if (!captionsEnabled || layout !== 1 || !session) return;
  const line = app.querySelector('#' + side + ' .caption');
  const part = text.replace(/<(?:speak|wait|blank|chunk_\d+|\|[^>]*\|)>/g, '');
  if (!part.trim()) return;
  const last = line.lastElementChild;
  const previous = last?.textContent || '';
  const oldTop = last?.getBoundingClientRect().top;
  // ASR may punctuate every short fragment, even in the middle of a sentence.
  const finished =
    previous.length >= (side === 'self' ? 8 : 1) &&
    /[。！？!?…]["'”’）)]?$/.test(previous.trimEnd());
  if (!line.classList.contains('active') || finished || previous.length >= 42) {
    line.append(document.createElement('span'));
    if (line.childElementCount > 3) line.firstElementChild.remove();
  }
  const current = line.lastElementChild;
  current.textContent += current.textContent ? part : part.trimStart();
  line.classList.add('visible', 'active');
  if (
    last?.offsetHeight &&
    !matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    const shift = oldTop - last.getBoundingClientRect().top;
    if (shift > 1) {
      line.animate([{ translate: `0 ${shift}px` }, { translate: '0 0' }], {
        duration: 220,
        easing: 'ease-out',
      });
    }
  }
  clearTimeout(captionTimers.get(line));
  const pause = setTimeout(() => {
    line.classList.remove('active');
    const expire = setTimeout(() => {
      line.classList.remove('visible');
      line.replaceChildren();
      captionTimers.delete(line);
    }, 14500);
    captionTimers.set(line, expire);
  }, 3500);
  captionTimers.set(line, pause);
}

function syncCaptionButton() {
  const button = app.querySelector('[data-action="captions"]');
  if (!button) return;
  button.setAttribute('aria-pressed', String(captionsEnabled));
  button.title = captionsEnabled ? '关闭双向字幕' : '开启双向字幕';
}

function start(retry = {}) {
  if (session) return;
  if (
    ['模型忙碌', '正在准备'].includes(availability) &&
    page.startsWith('home')
  ) {
    refreshAvailability();
    return notice(
      availability === '模型忙碌'
        ? '模型正在通话或处理视频，空闲后即可开始'
        : '模型准备中，请稍后再试',
    );
  }
  pendingReplay?.abort();
  document.querySelector('#notice').classList.remove('show');
  showLevels(0, 0);
  const current = new LiveCall(people[selected], refreshCall, (message) => {
    if (session === current) end(message);
  });
  Object.assign(current.state, retry);
  current.onCaption = showCaption;
  current.onLevels = showLevels;
  current.onConnected = () => {
    if (!current.state.paused)
      notice(
        current.state.mic ? '已接通，可以开始说话了' : '已接通，麦克风已静音',
      );
  };
  current.onRecording = (c) =>
    library
      .saveCall(c)
      .catch(() => notice('无法保存回放索引，请在通话结束后下载'));
  session = current;
  layout = 1;
  const headerLeft =
    '<span class="badge"><i></i><span id="callStatus"></span><span id="timer"></span></span><small class="model">Duo</small>';
  go(
    header(
      segment(modes, ['layout:0', 'layout:1', 'layout:2'], layout),
      btn(
        'devices',
        icon('devices') + '<span>音视频设置</span>',
        'deviceButton',
        '音视频设置',
      ),
      headerLeft,
    ) +
      `<section class="screens layout1">
       <figure id="role"><div class="waiting">${thumb(current.person)}
           <div role="status"><i></i><b></b><small></small>${btn('cancelCall', '取消呼叫')}</div></div>
         <div class="caption" aria-live="polite" aria-label="角色字幕"></div>
         <figcaption>${meter}${escape(current.person.name)}</figcaption>
       </figure>
       <figure id="self"><div class="cameraOff">摄像头已关闭</div>
         <div class="caption" aria-live="polite" aria-label="我的字幕"></div>
         <figcaption></figcaption>
       </figure>
     </section>
     <div class="controls"></div>`,
    'call',
  );
  app.querySelector('#role').prepend(current.roleCanvas);
  app.querySelector('#self').prepend(current.media.video);
  refreshCall();
  tick = setInterval(updateTimer, 500);
  current.connect();
}
function updateTimer() {
  if (session?.started)
    app.querySelector('#timer').textContent = clock(
      (performance.now() - session.started) / 1000,
    );
}
function refreshCall() {
  const { state: s, started, capturing } = session;
  const badge = app.querySelector('#callStatus');
  const issue = s.paused
    ? '缓冲已满，采集暂停'
    : s.stalled
      ? '响应延迟，等待恢复'
      : '';
  badge.textContent =
    issue || (started ? (s.recording ? '录制中' : '录像不可用') : '连接中');
  badge.parentElement.classList.toggle('unavailable', !!issue || !started);
  app
    .querySelector('.badge i')
    .classList.toggle('red', s.recording && !!started && !issue);
  const waiting = app.querySelector('.waiting');
  waiting.hidden = !!started;
  waiting.querySelector('b').textContent = s.label;
  waiting.querySelector('small').textContent = s.paused
    ? '采集已暂停，请稍候'
    : !s.mic
      ? '麦克风已静音'
      : capturing
        ? '正在收音，可以直接说话'
        : '请稍候，尚未开始收音';
  app.querySelector('.deviceButton').disabled = !session.media.tracks.audio;
  app.querySelector('.cameraOff').hidden = s.camera;
  app.querySelector('#self figcaption').innerHTML = s.mic
    ? meter + '我'
    : icon('mic') + '我 · 已静音';
  app.querySelector('.screens').className = 'screens layout' + layout;
  app
    .querySelectorAll('.seg button')
    .forEach((b, i) => b.classList.toggle('on', i === layout));
  app.querySelector('.controls').innerHTML =
    btn(
      'mic',
      icon('mic'),
      'circle ' + (s.mic ? 'enabled' : 'off'),
      s.mic ? '静音' : '开启麦克风',
    ) +
    btn(
      'cam',
      icon('video'),
      'circle ' + (s.camera ? 'enabled' : 'off'),
      s.camera ? '关闭摄像头' : '开启摄像头',
    ) +
    btn('cycle', icon('split'), 'circle', '切换布局') +
    (layout === 1
      ? btn('captions', '<span>CC</span>', 'circle cc', '双向字幕')
      : '') +
    btn(
      'rec',
      icon('record'),
      s.recording ? 'circle recording' : 'circle',
      '查看录制状态',
    ) +
    btn('end', icon('close'), 'circle hang', started ? '挂断' : '取消呼叫');
  syncCaptionButton();
  updateTimer();
}
let retryState;
function end(reason) {
  clearCaptions();
  clearInterval(tick);
  if (modal.open) modal.close();
  document.querySelector('#notice').classList.remove('show');
  const { mic, camera } = session.state;
  const connected = !!session.started;
  const c = session.finish();
  if (c) {
    calls.unshift(c);
    library
      .saveCall(c)
      .catch(() => notice('无法保存本地回放索引，请在离开前下载'));
  } else if (session.record) {
    library.deleteCall(session.record.id).catch(() => {});
  }
  session = null;
  if (reason) {
    retryState = { mic, camera };
    go(
      `<section class="empty interrupted">
      ${thumb(people[selected])}<h2>${connected ? '通话已中断' : '暂时无法接通'}</h2><p>${escape(reason)}</p>
      <div>${btn('home', '返回选角')}${btn('redial', icon('again') + '重新呼叫', 'primary')}</div>
      ${c ? btn('history', '查看本次回放') : ''}
    </section>`,
      'call',
    );
    return;
  }
  if (!c) {
    home();
    refreshAvailability();
    return;
  }
  record = c;
  track = 0;
  openReplay();
}

// Recover calls that were still being processed when the page was closed.
async function recoverCall(c) {
  const info = await waitForRecording(c.id, AbortSignal.timeout(20000));
  if (!calls.includes(c) || !c.pending) return;
  if (info.status === 'done' && info.output_blocks && info.input_blocks) {
    c.duration = info.output_frames / 24;
    c.pending = false;
    await library.saveCall(c);
    if (page.startsWith('home'))
      notice('已找回「' + c.name + '」的通话，可在回放中查看');
  } else {
    c.pending = false;
    c.failed = true;
    await library.saveCall(c);
  }
}

function openReplay() {
  pendingReplay?.abort();
  if (!record) return replay();
  const controller = (pendingReplay = new AbortController());
  const c = record;
  replay('正在生成通话录像…');
  prepareReplay(c.id, controller.signal)
    .then((info) => {
      if (controller.signal.aborted) return;
      if (c.pending || c.duration !== info.duration) {
        c.pending = false;
        c.duration = info.duration;
        library.saveCall(c).catch(() => notice('无法更新本地记录时长'));
      }
      Object.assign(c, info);
      replay();
    })
    .catch((err) => {
      if (!controller.signal.aborted) replay(err.message);
    });
}
function replay(message = '') {
  const c = record;
  const head = header(
    c ? segment(views, ['track:0', 'track:1', 'track:2'], track) : '',
    '',
    btn('home', icon('left'), 'circle', '返回首页') + logo,
  );
  if (!c) {
    go(
      head +
        '<section class="empty"><h1>还没有通话回放</h1>' +
        btn('home', '去选角色', 'primary') +
        '</section>',
      'replay',
    );
    return;
  }
  const sizes = message ? [0, 0, 0] : c.sizes;
  const tracks = trackNames
    .map((name, i) =>
      btn(
        'track:' + i,
        `${name}<small>${sizes[i] ? size(sizes[i]) : ''}</small>`,
      ),
    )
    .join('');
  const history = calls
    .map((item, i) =>
      btn(
        'replay:' + i,
        `${thumb(item)}<small>${escape(item.name)}　${item.failed ? '未完成' : item.pending ? '待确认' : clock(item.duration)}</small>`,
        item.id === c.id ? 'chosen' : '',
      ),
    )
    .join('');
  const date = new Date(c.date).toLocaleString('zh-CN', { hour12: false });
  const bytes = sizes.reduce((total, n) => total + n, 0);
  go(
    `${head}
    <section class="review">
      <div class="player">
        <video controls playsinline preload="auto"></video>
        ${btn('play', icon('play'), 'centerPlay', '播放回放')}
      </div>
      <aside class="details">
        <div class="identity">${thumb(c)}<div><h2>${escape(c.name)}</h2><small>${escape(c.intro)}</small></div></div>
        <div class="meta"><span>${date}</span><span>时长 ${clock(c.duration)}</span></div>
        <div class="pack">
          <strong>录屏分享包</strong><small>${bytes ? size(bytes) : ''}</small>
          <p>${c.partial ? '通话末尾可能不完整' : '下载同框、角色和本人三路 MP4'}</p>${tracks}
        </div>
        <div class="export">
          ${btn('download', icon('down') + '下载录屏分享包', 'primary')}
          <div>
            ${btn('share', icon('share') + '分享')}
            ${btn('again', icon('again') + '再聊一次')}
            ${btn('delete', icon('trash'), 'danger', '删除回放')}
          </div>
        </div>
      </aside>
    </section>
    <div class="historyRail">${history}</div>`,
    'replay',
  );
  const player = app.querySelector('.player');
  if (message) {
    player.textContent = message;
    if (!message.startsWith('正在生成')) {
      player.classList.add('replayError');
      player.insertAdjacentHTML('beforeend', btn('reloadReplay', '重新加载'));
    }
    app
      .querySelectorAll(
        '[data-action^="track:"],[data-action="download"],[data-action="share"]',
      )
      .forEach((b) => (b.disabled = true));
    return;
  }
  const v = player.querySelector('video');
  bindPlayButton(v);
  v.onerror = () => notice('回放加载失败，请检查连接或录像是否仍可用');
  v.src = clipUrl(c.id, track);
}
function bindPlayButton(video) {
  const overlay = app.querySelector('.centerPlay');
  const sync = () => {
    overlay.hidden =
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.paused;
  };
  for (const event of ['loadeddata', 'play', 'pause', 'ended', 'emptied'])
    video.addEventListener(event, sync);
  sync();
}

async function shareReplay(call) {
  try {
    if (!navigator.share) throw Error();
    const clip = await getClip(call.id, 0);
    const file = new File([clip], call.name + '.mp4', { type: 'video/mp4' });
    if (navigator.canShare?.({ files: [file] })) {
      await navigator.share({ files: [file] });
      return;
    }
  } catch (error) {
    if (error.name === 'AbortError') return;
  }
  await downloadPackage(call);
  notice('已改为下载 ZIP 分享包，可发送给朋友');
}

async function act(raw) {
  const [a, n] = raw.split(':');
  if (a === 'dismiss') {
    modal.close();
    return;
  }
  if (a === 'vibe') {
    modal
      .querySelectorAll('.chips button')
      .forEach((b) => b.classList.toggle('on', b.textContent === n));
    return;
  }
  if (a === 'retry') return init();
  if (a === 'reloadReplay') return openReplay();
  if (a === 'redial') return start(retryState);
  if (a === 'devices') {
    devicesDialog(session);
    return;
  }
  if (a === 'new') return roleEditor(null, people[selected], saveRole);
  if (a === 'manage') return manageRole(Number(n));
  if (['edit', 'copy', 'default', 'remove', 'confirmRemove'].includes(a)) {
    const i = Number(n),
      p = people[i];
    if (!p || p.setup) return;
    if (a === 'edit' || a === 'copy') {
      const draft =
        a === 'edit'
          ? p
          : { ...p, id: null, name: p.name.slice(0, 9) + ' 副本' };
      return roleEditor(draft, p, saveRole);
    }
    if (a === 'remove') {
      dialog(`<h2>删除「${escape(p.name)}」？</h2>
        <p>角色照片和设定将从角色库中移除，已有通话回放会保留。</p>
        ${btn('confirmRemove:' + i, '确认删除', 'danger')}`);
      return;
    }
    if (a === 'default') {
      const reset = library.defaultId() === p.id;
      library.defaultId(reset ? null : p.id);
      selected = i;
      modal.close();
      home();
      notice(reset ? '已恢复默认选角' : '下次打开将优先选中这个角色');
      return;
    }
    await library.deletePersona(p.id);
    people.splice(i, 1);
    if (selected > i) selected--;
    selected = Math.min(selected, people.length - 1);
    if (library.defaultId() === p.id) library.defaultId(null);
    modal.close();
    home();
    notice('已删除角色');
    return;
  }
  if (a === 'focus' || a === 'grid') {
    view = a;
    home();
    return;
  }
  if (a === 'next' || a === 'prev' || a === 'pick' || a === 'card') {
    selected =
      a === 'next'
        ? (selected + 1) % people.length
        : a === 'prev'
          ? (selected + people.length - 1) % people.length
          : Number(n);
    home();
    return;
  }
  if (a === 'home') {
    home();
    return;
  }
  if (a === 'history' || a === 'replay') {
    record = calls[a === 'history' ? 0 : Number(n)];
    track = 0;
    openReplay();
    return;
  }
  if (a === 'start' || a === 'talk' || a === 'again') {
    if (a === 'talk') selected = Number(n);
    if (a === 'again') {
      const i = people.findIndex((p) => p.id === record.personaId);
      if (i < 0) return notice('原角色已删除，请返回首页重新选角');
      selected = i;
    }
    start();
    return;
  }
  if (a === 'end' || a === 'cancelCall') {
    end();
    return;
  }
  if (a === 'captions') {
    captionsEnabled = !captionsEnabled;
    if (!captionsEnabled) clearCaptions();
    syncCaptionButton();
    try {
      localStorage.setItem('duo.captions', captionsEnabled ? 'on' : 'off');
    } catch {
      // The switch also works without persistent storage.
    }
    return;
  }
  if (a === 'layout' || a === 'cycle') {
    clearCaptions();
    layout = a === 'cycle' ? (layout + 1) % 3 : Number(n);
    refreshCall();
    return;
  }
  if (a === 'rec') {
    notice(
      session.state.recording
        ? '服务端正在自动录制，挂断后可回放和下载'
        : '当前没有可用的录像',
    );
    return;
  }
  if (a === 'mic' || a === 'cam') {
    const key = a === 'cam' ? 'camera' : 'mic';
    session.state[key] = !session.state[key];
    session.applyDevices();
    refreshCall();
    return;
  }
  if (a === 'track') {
    const old = app.querySelector('video'),
      at = old.currentTime,
      play = !old.paused;
    track = Number(n);
    replay();
    const v = app.querySelector('video');
    v.onloadedmetadata = () => {
      v.currentTime = at;
      if (play) v.play().catch(() => {});
    };
    return;
  }
  if (a === 'download') {
    notice('正在获取三路视频并打包…');
    await downloadPackage(record);
    notice('已生成 ZIP 分享包');
    return;
  }
  if (a === 'play') {
    await app.querySelector('video').play();
    return;
  }
  if (a === 'share') {
    await shareReplay(record);
    return;
  }
  if (a === 'delete') {
    dialog(
      '<h2>移除这条回放记录？</h2><p>仅从本机列表移除，服务端录像按原有策略保留。</p>' +
        btn('confirmDelete', '删除回放', 'primary'),
    );
    return;
  }
  if (a === 'confirmDelete') {
    await library.deleteCall(record.id);
    calls = calls.filter((c) => c.id !== record.id);
    record = calls[0];
    track = 0;
    modal.close();
    openReplay();
  }
}
document.addEventListener('click', async (e) => {
  if (e.target === modal) {
    const r = modal.getBoundingClientRect();
    if (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    )
      modal.close();
  }
  const button = e.target.closest('[data-action]'),
    card = e.target.closest('[data-card]');
  if (!button && card) {
    selected = Number(card.dataset.card);
    home();
    return;
  }
  if (!button || busy) return;
  busy = true;
  try {
    await act(button.dataset.action);
  } catch (err) {
    if (err.name !== 'AbortError') notice('操作未完成：' + err.message);
  } finally {
    busy = false;
  }
});
document.addEventListener('keydown', (e) => {
  if (busy || modal.open) return;
  if (e.target.matches('[data-card]') && e.key === 'Enter') {
    selected = Number(e.target.dataset.card);
    e.target.click();
    app.querySelector('.active .primary')?.focus();
  }
  if (
    page === 'home focus' &&
    people.length > 1 &&
    ['ArrowLeft', 'ArrowRight'].includes(e.key)
  ) {
    e.preventDefault();
    act(e.key === 'ArrowLeft' ? 'prev' : 'next');
  }
});
let availability = '正在连接';
function updateBadges() {
  for (const el of app.querySelectorAll('.homeStatus')) {
    el.textContent = availability;
    el.parentElement.classList.toggle(
      'unavailable',
      availability !== '随时可聊',
    );
  }
}
async function refreshAvailability() {
  try {
    const service = await status();
    availability = !service.ready
      ? '正在准备'
      : service.busy
        ? '模型忙碌'
        : '随时可聊';
    updateBadges();
    return true;
  } catch {
    availability = '连接中断';
    updateBadges();
    return false;
  }
}
async function init() {
  go('<section class="empty" role="status">正在连接 Duo…</section>', 'home');
  try {
    const [presets, connected] = await Promise.all([
      loadPresets(),
      refreshAvailability(),
    ]);
    if (!connected) throw Error('Duo 服务连接失败');
    people = presets;
  } catch (err) {
    go(
      '<section class="empty"><h2>无法加载 Duo 角色</h2><p>' +
        escape(err.message) +
        '</p>' +
        btn('retry', '重新连接', 'primary') +
        '</section>',
      'home',
    );
    return;
  }
  try {
    const [custom, saved] = await Promise.all([
      library.personas(),
      library.calls(),
    ]);
    people.push(...custom);
    const defaultId = library.defaultId();
    const index = people.findIndex((p) => p.id === defaultId);
    if (index >= 0) selected = index;
    calls = saved;
    for (const c of calls.filter((c) => c.pending)) {
      recoverCall(c).catch(() => {
        // An unavailable recording can still be opened manually from history.
        if (page.startsWith('home')) notice('有录像待确认，请稍后在回放中查看');
      });
    }
  } catch {
    notice('浏览器存储不可用');
  }
  home();
  setInterval(() => {
    if (page.startsWith('home') && !document.hidden) refreshAvailability();
  }, 5000);
}
window.addEventListener('pagehide', () => {
  clearCaptions();
  if (modal.open) modal.close();
  session?.finish();
  pendingReplay?.abort();
});
window.addEventListener('pageshow', (e) => {
  if (e.persisted) location.reload();
});
init();
