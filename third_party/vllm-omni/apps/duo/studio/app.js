import './style.css';
import {
  loadPresets,
  library,
  trackNames,
  status,
  prepareReplay,
  listCalls,
  removeCall,
  clipUrl,
  getClip,
  downloadPackage,
} from './service.js';
import { LiveCall } from './live.js';
import { bindCarousel } from './carousel.js';
import { portraits } from './portraits.js';
import { createBackdrop } from './backdrop.js';
import { getAsrPreset, getSeed, getSpeakerMode, initDevices } from './media.js';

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
  syncGallery,
  devicesDialog,
  runtimeDialog,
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

const modes = ['原画沉浸', '双人分屏', '输出小窗'];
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
  busy = false,
  speakerGateAvailable = false;

function header(center, right, left = logo) {
  return `<header><div>${left}</div>${center}<aside>${right}</aside></header>`;
}

// Before an image has a source its box can be only one line of alt text.
function portraitTarget(img) {
  return img.closest('.tile') || img;
}

let portraitObserver;
let preloadMargin;
function observePortraits() {
  const tile = app.querySelector('.tiles .tile');
  let margin = 0;
  if (tile) {
    const rowGap = parseFloat(getComputedStyle(tile.parentElement).rowGap);
    margin = Math.ceil(2 * (tile.getBoundingClientRect().height + rowGap));
  }
  if (margin === preloadMargin) return;
  preloadMargin = margin;
  portraitObserver?.disconnect();
  if ('IntersectionObserver' in window) {
    portraitObserver = new IntersectionObserver(
      (entries, observer) => {
        if (observer !== portraitObserver) return;
        const visible = [];
        for (const { target, isIntersecting } of entries) {
          if (!target.isConnected) continue;
          const img = target.matches('img') ? target : target.querySelector('img');
          if (!img?.dataset.portrait) continue;
          if (isIntersecting) visible.push(img);
          else portraits.forget(img);
        }
        portraits.show(...visible);
      },
      { rootMargin: `${margin}px 0px` },
    );
  }
  const images = app.querySelectorAll(
    '.tile img[data-portrait], .rail img[data-portrait], .historyRail img[data-portrait]',
  );
  if (portraitObserver) {
    for (const img of images) portraitObserver.observe(portraitTarget(img));
  } else portraits.show(...images);
}

const gridObserver = new ResizeObserver(observePortraits);

const promptObserver = new ResizeObserver((entries) => {
  const buttons = entries.map(({ target }) => target.nextElementSibling);
  for (const button of buttons) button.hidden = true;
  const overflow = entries.map(
    ({ target }) => target.scrollHeight > target.clientHeight + 1,
  );
  buttons.forEach((button, i) => (button.hidden = !overflow[i]));
});

function go(html, cls) {
  carousel?.stop();
  carousel = null;
  backdropView?.destroy();
  backdropView = null;
  promptObserver.disconnect();
  gridObserver.disconnect();
  preloadMargin = undefined;
  portraitObserver?.disconnect();
  portraitObserver = null;
  app.querySelectorAll('.player video').forEach((v) => v.pause());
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

const runtimeButton = btn('runtimeInfo', icon('info'), 'circle', '运行参数');

function home() {
  pendingReplay?.abort();
  const head = header(
    segment(
      [icon('focus') + '聚焦', icon('grid') + '宫格'],
      ['focus', 'grid'],
      view === 'focus' ? 0 : 1,
    ),
    runtimeButton +
      btn('devices', icon('devices'), 'circle', '音视频设置与本机预览') +
      btn('history', icon('history') + '回放') +
      btn('sync', icon('sync') + '同步'),
  );
  if (view === 'grid') renderGrid(head);
  else renderFocus(head);
  app
    .querySelectorAll('.rolePrompt p')
    .forEach((p) => promptObserver.observe(p));
  updateBadges();
  app
    .querySelector('.rail .chosen')
    ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  observePortraits();
  const tile = app.querySelector('.tiles .tile');
  if (tile) gridObserver.observe(tile);
}

const badge =
  '<span class="badge"><i></i><span class="homeStatus"></span></span>';

let carousel;
let backdropView;

function renderFocus(head) {
  const p = people[selected];
  const actions =
    btn('talk', icon('video') + '开始通话', 'primary') +
    btn('start', icon('split') + '开始面对面');
  const arrows =
    people.length > 1
      ? btn('prev', icon('left'), 'arrow prev', '上一个角色') +
        btn('next', icon('right'), 'arrow next', '下一个角色')
      : '';
  const thumbnails = people
    .map((person, i) =>
      btn(
        'pick:' + i,
        thumb(person, true),
        i === selected ? 'chosen' : '',
        escape(person.name),
      ),
    )
    .join('');
  go(
    `<div class="backdrop" aria-hidden="true"></div>
    ${head}
    <section class="focusArea">
      <div class="deck">${badge}${manageButton(selected)}${arrows}</div>
      <div class="bio">
        <h1>${escape(p.name)}</h1>${rolePrompt(p, selected)}
        <div class="actions">${actions}</div>
      </div>
    </section>
    <div class="rail">${plus()}<span class="divider"></span>${thumbnails}</div>`,
    'home focus',
  );

  const deck = app.querySelector('.deck');
  const statusBadge = deck.querySelector('.badge');
  backdropView = createBackdrop(app.querySelector('.backdrop'));
  const rail = app.querySelectorAll('.rail [data-action^="pick:"]');
  const cards = new Map();
  const count = people.length;
  const wrap = (i) => ((i % count) + count) % count;
  let loadTimer;
  let needsImages = true;

  function createCard(i) {
    const person = people[i];
    const card = document.createElement('button');
    card.type = 'button';
    card.dataset.action = 'card:' + i;
    card.setAttribute('aria-label', person.name);
    card.innerHTML = `${thumb(person)}<b>${escape(person.name)}</b>`;
    deck.prepend(card);
    portraits.preview(card.firstChild);
    cards.set(i, card);
    return card;
  }

  function loadNearby() {
    loadTimer = null;
    needsImages = false;
    // Only the current window can start full-size requests, center first.
    for (const offset of [0, -1, 1, -2, 2]) {
      const img = cards.get(wrap(selected + offset))?.firstChild;
      if (img) portraits.show(img);
    }
    rail[selected].scrollIntoView({ block: 'nearest', inline: 'nearest' });
    const person = people[selected];
    const primary = person.thumbnail || person.image;
    const cardImg = cards.get(selected)?.firstChild;
    const railImg = rail[selected]?.querySelector('img');
    const readyImage =
      cardImg?.complete && cardImg.naturalWidth > 0
        ? cardImg
        : railImg?.complete && railImg.naturalWidth > 0
          ? railImg
          : null;
    backdropView?.setImage({ primary, fallback: person.image, readyImage });
  }

  function selectCenter(index) {
    needsImages = true;
    rail[selected].classList.remove('chosen');
    selected = index;
    rail[index].classList.add('chosen');
    const person = people[index];
    app.querySelector('.bio h1').textContent = person.name;
    const prompt = app.querySelector('.bio .rolePrompt');
    promptObserver.unobserve(prompt.querySelector('p'));
    prompt.outerHTML = rolePrompt(person, index);
    promptObserver.observe(app.querySelector('.bio .rolePrompt p'));
    deck.querySelector('.manage')?.remove();
    deck.insertAdjacentHTML('beforeend', manageButton(index));
  }

  function paint(position, canLoad = true) {
    const center = Math.round(position);
    // Keep five visible slots and one entering card, without repeating a person.
    const length = Math.min(count, 6);
    const first = Math.ceil(position - length / 2);
    const visible = new Set();
    for (let slot = first; slot < first + length; slot++) {
      const offset = slot - position;
      const distance = Math.abs(offset);
      if (distance >= length / 2) continue;
      const i = wrap(slot);
      visible.add(i);
      const card = cards.get(i) || createCard(i);
      const relative = slot - center;
      const cls =
        'portrait ' + (Math.abs(relative) <= 2 ? 'pos' + (relative + 2) : 'edge');
      if (card.className !== cls) card.className = cls;
      card.style.setProperty('--offset', offset);
      card.style.setProperty('--distance', distance);
    }
    for (const [i, card] of cards) {
      if (visible.has(i)) continue;
      portraits.forget(card.firstChild);
      card.remove();
      cards.delete(i);
    }
    const index = wrap(center);
    const active = cards.get(index);
    if (statusBadge.parentNode !== active) active.append(statusBadge);
    if (!canLoad || selected !== index) {
      clearTimeout(loadTimer);
      loadTimer = null;
    }
    if (selected !== index) selectCenter(index);
    if (canLoad && needsImages && !loadTimer) loadTimer = setTimeout(loadNearby, 100);
  }

  paint(selected, false);
  loadNearby();
  if (count > 1) {
    const gestures = bindCarousel(
      deck,
      selected,
      count,
      () => !busy && !session && !modal.open,
      paint,
    );
    carousel = {
      moveTo: gestures.moveTo,
      settle() {
        gestures.stop();
        paint(selected);
      },
      stop() {
        gestures.stop();
        clearTimeout(loadTimer);
      },
    };
  }
}

function description(person) {
  return (person.prompt || person.intro || '')
    .trim()
    .replace(/(?<=[a-zA-Z0-9.,!?])\s*[\r\n]\s*(?=[a-zA-Z0-9])/g, ' ')
    .replace(/\s*[\r\n]\s*/g, '');
}

function rolePrompt(person, index) {
  return `<div class="rolePrompt">
    <p>${escape(description(person))}</p>
    <button type="button" data-action="prompt:${index}" hidden>展示全文</button>
  </div>`;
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
    <article class="tile">
      ${thumb(p)}${badge}${manageButton(i)}
      <div>
        <h2>${escape(p.name)}</h2>${rolePrompt(p, i)}
        <div class="tileAction"><div>${btn('talk:' + i, icon('video') + '开始面对面', 'primary')}</div></div>
      </div>
    </article>`,
    )
    .join('');
  go(`${head}<section class="tiles">${add}${tiles}</section>`, 'home grid');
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
    app
      .querySelectorAll('.tile')
      [selected]?.scrollIntoView({ block: 'nearest' });
  if (talk) start({ inline: view === 'focus' });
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
  for (const line of app.querySelectorAll('.caption, .tokens')) {
    const timer = captionTimers.get(line);
    clearTimeout(timer);
    line.textContent = '';
    line.classList.remove('visible', 'active');
  }
  captionTimers.clear();
}

// Display the decoded text attached to the actual playback block. The
// protocol encodes a wait as video.action with an empty transcript.
function showTokens() {
  if (!session?.developer || layout !== 1) return;
  const lines = ['self', 'role'].map((side) =>
    app.querySelector('#' + side + ' .tokens'),
  );
  for (const [i, line] of lines.entries()) {
    if (!session.tokenRows.length) continue;
    const track = line.firstElementChild || line.appendChild(document.createElement('div'));
    const previous = track.lastElementChild;
    const oldTop = previous?.getBoundingClientRect().top;
    const first = session.tokenRows[0].index;
    while (track.firstChild && Number(track.firstChild.dataset.block) < first) {
      track.firstChild.remove();
    }
    for (const [j, { index, input, action, text }] of session.tokenRows.entries()) {
      const row = track.children[j] || track.appendChild(document.createElement('span'));
      row.dataset.block = index;
      // Frame V5 inserts <blank> when the committed user body is empty.
      const value = i === 0
        ? (input ? input.text || '<blank>' : '—')
        : text || (action === 'wait' ? '<wait>' : '—');
      if (row.textContent !== value) row.textContent = value;
      row.classList.toggle('inferredBlank', i === 0 && !!input && !input.text);
    }
    // Measure the previous row, even when trimming history. A transcript
    // update in place should not restart an ongoing slide.
    if (!previous?.offsetHeight || matchMedia('(prefers-reduced-motion: reduce)').matches) continue;
    const shift = oldTop - previous.getBoundingClientRect().top;
    if (shift > 0.5) {
      const timing = { duration: 440, easing: 'ease-out' };
      track.animate(
        [{ transform: `translateY(${shift}px)` }, { transform: 'translateY(0)' }],
        { ...timing, composite: 'add' },
      );
      // Reveal the new row as the previous ones rise from the center.
      previous.nextElementSibling?.animate(
        [
          { clipPath: 'inset(0 0 100%)', opacity: 0 },
          { clipPath: 'inset(0 0 0%)', opacity: 1 },
        ],
        timing,
      );
    }
  }
}

function showCaption(side, text) {
  if (!session || layout !== 1 || !captionsEnabled || session.developer) return;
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
  button.disabled = !!session.developer;
  button.setAttribute(
    'aria-pressed',
    String(captionsEnabled && !session.developer),
  );
  button.title = session.developer
    ? '开发者模式仅显示 token'
    : captionsEnabled
      ? '关闭双向字幕'
      : '开启双向字幕';
}

function start({ inline = false, retry = {} } = {}) {
  if (session) return;
  if (
    !LiveCall.closing &&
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
  carousel?.settle();
  pendingReplay?.abort();
  document.querySelector('#notice').classList.remove('show');
  showLevels(0, 0);
  const current = new LiveCall(
    people[selected],
    refreshCall,
    (message) => {
      if (session === current) end(message);
    },
    getSpeakerMode(),
    getAsrPreset(),
    getSeed(),
  );
  Object.assign(current.state, retry);
  current.onCaption = showCaption;
  current.onLevels = showLevels;
  current.onConnected = () => {
    if (!current.state.paused)
      notice(
        current.state.mic ? '已接通，可以开始说话了' : '已接通，麦克风已静音',
      );
  };
  current.onRecording = (c) => library.saveCall(c).catch(() => {});
  session = current;
  portraits.pause(true);
  current.onDecisionError = (choice) => {
    if (choice === 'save') notice('保存未确认，录像可能未保存，请到回放中核对');
  };
  current.onReleased = () => {
    if (!session && page.startsWith('home')) refreshAvailability();
  };
  current.inline = inline;
  current.developer = !inline;
  if (!current.inline) current.onTokens = showTokens;
  layout = current.inline ? 2 : 1;
  const headerLeft =
    '<span class="badge"><i></i><span id="callStatus"></span><span id="timer"></span></span><small class="model">Duo</small>';
  const roleOrientation =
    current.person?.setup?.orientation === 'landscape' ? 'landscape' : 'portrait';
  const screens = `<section class="screens layout${layout}">
       <figure id="role" data-orientation="${roleOrientation}"><div class="waiting">${thumb(current.person)}
           <div role="status"><i></i><b></b><small></small></div></div>
         <div class="caption" aria-live="polite" aria-label="角色字幕"></div>
         <div class="tokens" aria-label="角色 token"></div>
         <figcaption>${meter}${escape(current.person.name)}</figcaption>
       </figure>
       <figure id="self"><div class="cameraOff">摄像头已关闭</div>
         <div class="caption" aria-live="polite" aria-label="我的字幕"></div>
         <div class="tokens" aria-label="我的 token"></div>
         <figcaption></figcaption>
       </figure>     </section>`;
  if (current.inline) {
    app.classList.add('inCall');
    app.querySelector('.pos2 .badge').remove();
    app.querySelector('.deck').insertAdjacentHTML('beforeend', screens);
    app.querySelector('#role').insertAdjacentHTML('beforeend', headerLeft);
    app.querySelector('.actions').innerHTML = '<div class="controls"></div>';
    app.querySelector('[data-action="devices"]').classList.add('deviceButton');
  } else {
    go(
      header(
        segment(modes, ['layout:0', 'layout:1', 'layout:2'], layout),
        runtimeButton +
          btn('devices', icon('devices'), 'circle deviceButton', '音视频设置'),
        headerLeft,
      ) +
        screens +
        '<div class="controls"></div>' +
        btn('developer', '&lt;/&gt; 开发者模式', 'developer'),
      'call',
    );
  }
  portraits.show(app.querySelector('.waiting img'));
  current.metrics.mount(app.querySelector('header'), current);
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
    ? meter + '我' + (s.speakerNote ? ' · ' + escape(s.speakerNote) : '')
    : icon('mic') + '我 · 已静音';
  app.querySelector('.screens').className = 'screens layout' + layout;
  if (!session.inline) {
    app.classList.toggle('tokenMode', !!session.developer);
    app
      .querySelector('.developer')
      .setAttribute('aria-pressed', String(!!session.developer));
    app
      .querySelectorAll('.seg button')
      .forEach((b, i) => b.classList.toggle('on', i === layout));
  }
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
    (session.inline ? '' : btn('cycle', icon('split'), 'circle', '切换布局')) +
    (layout === 1
      ? btn('captions', '<span>CC</span>', 'circle cc', '双向字幕')
      : '') +
    btn('end', '挂断', 'hang', '挂断并丢弃录像') +
    btn('saveEnd', '挂断+保存', 'primary');
  syncCaptionButton();
  updateTimer();
}
let retryState;
function end(reason, decision, switching = false) {
  if (!session) return;
  clearCaptions();
  clearInterval(tick);
  if (modal.open) modal.close();
  document.querySelector('#notice').classList.remove('show');
  const { mic, camera } = session.state;
  const connected = !!session.started;
  const inline = session.inline;
  const c = session.finish(decision);
  availability = '正在连接';
  if (session.record && decision !== 'save')
    library.deleteCall(session.record.id).catch(() => {});
  session = null;
  portraits.pause(false);
  if (switching) return;
  if (inline || !reason) {
    home();
    if (!LiveCall.closing) refreshAvailability();
    if (reason) notice(reason);
    return;
  }
  retryState = { mic, camera };
  go(
    `<section class="empty interrupted">
      ${thumb(people[selected])}<h2>${connected ? '通话已中断' : '暂时无法接通'}</h2><p>${escape(reason)}</p>
      <div>${btn('home', '返回选角')}${btn('redial', icon('again') + '重新呼叫', 'primary')}</div>
      ${c ? btn('history', '查看本次回放') : ''}
    </section>`,
    'call',
  );
  portraits.show(app.querySelector('.interrupted img'));
}

function cover(item, small = false) {
  return item.image
    ? thumb(item, small)
    : '<span class="coverFallback">' + icon('video') + '</span>';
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
        library.saveCall(c).catch(() => {});
      }
      Object.assign(c, info);
      if (!info.sizes.some(Boolean)) throw Error('录像文件缺失');
      const trackAvailable =
        track === 3
          ? Boolean(info.sizes[3] || (info.sizes[1] && info.sizes[2]))
          : Boolean(info.sizes[track]);
      if (!trackAvailable) track = info.sizes.findIndex(Boolean);
      replay();
    })
    .catch((err) => {
      if (!controller.signal.aborted) {
        if (err.message === '录像保存失败') {
          c.pending = false;
          c.failed = true;
        }
        replay(err.message);
      }
    });
}
function replay(message = '') {
  const c = record;
  const head = header(
    '',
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
  const sizes = message ? [0, 0, 0, 0] : c.sizes;
  const pipNote = message
    ? ''
    : sizes[3]
      ? size(sizes[3])
      : sizes[1] && sizes[2]
        ? '双路同步'
        : '缺少原片';
  const notes = sizes
    .slice(0, 3)
    .map((bytes) => (bytes ? size(bytes) : message ? '' : '未归档'));
  notes.push(pipNote);
  const tracks = trackNames
    .map((name, i) =>
      btn(
        'track:' + i,
        `${name}<small>${notes[i]}</small>`,
        i === track ? 'on' : '',
      ),
    )
    .join('');
  const history = calls
    .map((item, i) =>
      btn(
        'replay:' + i,
        `${cover(item, true)}<small>${escape(item.name)}　${item.failed ? '保存失败' : item.pending ? '归档中' : clock(item.duration)}</small>`,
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
        <div class="identity">${cover(c)}<div><h2>${escape(c.name)}</h2><small>${escape(c.intro)}</small></div></div>
        <div class="meta"><span>${date}</span><span>时长 ${clock(c.duration)}</span></div>
        <div class="pack">
          <strong>回放布局</strong>
          ${tracks}
          <p>${c.pending ? '归档完成后可播放和删除' : bytes ? '分享包包含已归档的 MP4 · ' + size(bytes) : ''}</p>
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
  portraits.show(...app.querySelectorAll('.details img'));
  observePortraits();
  const player = app.querySelector('.player');
  app.querySelector('[data-action="delete"]').disabled = !!c.pending;
  app.querySelector('[data-action="again"]').disabled = !people.some(
    (p) => p.id === c.personaId,
  );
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
  if (sizes.slice(0, 3).some((n) => !n))
    app.querySelector('.pack p').textContent = '仅提供已归档的视频';
  const hasPipFile = Boolean(sizes[3]);
  for (const button of app.querySelectorAll('[data-action^="track:"]')) {
    const i = Number(button.dataset.action.split(':')[1]);
    button.disabled =
      i === 3 ? !hasPipFile && (!sizes[1] || !sizes[2]) : !sizes[i];
  }
  bindPlayButton(v);
  v.onerror = () => notice('回放加载失败，请检查连接或录像是否仍可用');
  const useLegacyPip = track === 3 && !hasPipFile;
  v.src = clipUrl(c.id, useLegacyPip ? 1 : track);
  if (useLegacyPip) attachInput(v, c.id);
}
function attachInput(role, id) {
  const stage = document.createElement('div');
  stage.className = 'pipReplay';
  role.replaceWith(stage);
  const input = document.createElement('video');
  input.playsInline = true;
  input.className = 'pipInput';
  input.src = clipUrl(id, 2);
  stage.append(role, input);
  const sync = () => {
    if (!stage.isConnected) return;
    if (
      Math.abs(input.currentTime - role.currentTime) > 0.08 &&
      role.currentTime < input.duration
    )
      input.currentTime = role.currentTime;
    input.playbackRate = role.playbackRate;
    input.volume = role.volume;
    input.muted = role.muted;
  };
  const resume = () => {
    sync();
    if (
      stage.isConnected &&
      !role.paused &&
      !role.seeking &&
      role.readyState >= 3 &&
      !(role.currentTime >= input.duration)
    )
      input.play().catch((e) => {
        if (e.name !== 'AbortError') notice('用户录像播放失败');
      });
  };
  role.addEventListener('loadedmetadata', () => {
    stage.style.aspectRatio = role.videoWidth + '/' + role.videoHeight;
    stage.style.setProperty('--ratio', role.videoWidth / role.videoHeight);
  });
  for (const event of ['timeupdate', 'volumechange', 'ratechange'])
    role.addEventListener(event, sync);
  for (const event of ['pause', 'waiting', 'seeking', 'ended'])
    role.addEventListener(event, () => input.pause());
  for (const event of ['playing', 'seeked'])
    role.addEventListener(event, resume);
  input.addEventListener('loadedmetadata', resume);
  role.addEventListener('canplay', resume);
  input.addEventListener('error', () => {
    if (stage.isConnected) notice('用户录像加载失败，请重新加载回放');
  });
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
  if (a === 'focusHome') {
    if (session) return notice('通话中，请先挂断或保存录像');
    if (!people.length) return;
    if (modal.open) modal.close();
    view = 'focus';
    if (page !== 'home focus') home();
    else {
      const behavior = matchMedia('(prefers-reduced-motion: reduce)').matches
        ? 'auto'
        : 'smooth';
      window.scrollTo({ top: 0, behavior });
      app.scrollTo?.({ top: 0, behavior });
    }
    return;
  }
  if (a === 'dismiss') {
    modal.close();
    return;
  }
  if (a === 'prompt') {
    const person = people[Number(n)];
    return dialog(
      `<h2>${escape(person.name)}</h2><p class="fullPrompt">${escape(description(person))}</p>`,
    );
  }
  if (a === 'vibe') {
    modal
      .querySelectorAll('.chips button')
      .forEach((b) => b.classList.toggle('on', b.textContent === n));
    return;
  }
  if (a === 'sync') {
    if (session) return;
    const button = app.querySelector('[data-action="sync"]');
    const result = await syncGallery(button, people, selected).catch((err) => {
      notice(err.message);
    });
    if (!result) return;
    people = result.people;
    selected = result.selected;
    home();
    portraits.preload(people);
    return notice(result.message);
  }
  if (a === 'retry') return init();
  if (a === 'reloadReplay') return openReplay();
  if (a === 'redial') return start({ retry: retryState });
  if (a === 'runtimeInfo') {
    runtimeDialog(() => ({
      session,
      layout: modes[layout],
      captionsEnabled,
      speakerGateAvailable,
    }));
    return;
  }
  if (a === 'devices') {
    devicesDialog(session, speakerGateAvailable);
    return;
  }
  if (session?.inline && ['grid', 'history', 'new', 'manage'].includes(a))
    return notice('请先挂断当前通话');
  if (session?.inline && a === 'focus') return;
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
    const next =
      a === 'next'
        ? (selected + 1) % people.length
        : a === 'prev'
          ? (selected + people.length - 1) % people.length
          : Number(n);
    if (next === selected) return;
    if (carousel && !session) return carousel.moveTo(next);
    if (session?.inline) end(null, 'discard', true);
    selected = next;
    home();
    return;
  }
  if (a === 'home') {
    home();
    return;
  }
  if (a === 'history' || a === 'replay') {
    if (a === 'history') {
      try {
        calls = await listCalls(people);
      } catch {
        return notice('无法获取服务器录像列表，请重试');
      }
    }
    record =
      a === 'history'
        ? calls.find((c) => !c.pending && !c.failed) || calls[0]
        : calls[Number(n)];
    track = 0;
    openReplay();
    return;
  }
  if (a === 'start' || a === 'talk' || a === 'again') {
    if (session) return;
    if (a === 'talk' && n !== undefined) selected = Number(n);
    if (a === 'again') {
      const i = people.findIndex((p) => p.id === record.personaId);
      if (i < 0) return notice('原角色已删除，请返回首页重新选角');
      selected = i;
    }
    start({ inline: a === 'start' });
    return;
  }
  if (a === 'end' || a === 'saveEnd') {
    end(null, a === 'end' ? 'discard' : 'save');
    return;
  }
  if (a === 'developer') {
    clearCaptions();
    session.developer = !session.developer;
    if (session.developer) layout = 1;
    refreshCall();
    showTokens();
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
    if (layout !== 1) session.developer = false;
    refreshCall();
    showTokens();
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
    if (Number(n) === track) return;
    const old = app.querySelector('video'),
      at = old.currentTime,
      play = !old.paused,
      volume = old.volume,
      muted = old.muted;
    track = Number(n);
    replay();
    const v = app.querySelector('video');
    v.volume = volume;
    v.playbackRate = old.playbackRate;
    v.muted = muted;
    v.onloadedmetadata = () => {
      v.currentTime = Math.min(at, v.duration);
      if (play) v.play().catch(() => {});
    };
    return;
  }
  if (a === 'download') {
    notice('正在获取录像并打包…');
    await downloadPackage(record);
    notice('已生成 ZIP 分享包');
    return;
  }
  if (a === 'play') {
    await app.querySelector('.player video').play();
    return;
  }
  if (a === 'share') {
    await shareReplay(record);
    return;
  }
  if (a === 'delete') {
    dialog(
      '<h2>移除这条回放记录？</h2><p>将永久删除服务器上的本次通话录像，所有用户都将无法回放。</p>' +
        btn('confirmDelete', '删除回放', 'primary'),
    );
    return;
  }
  if (a === 'confirmDelete') {
    try {
      await removeCall(record.id);
    } catch {
      return notice('服务器删除失败，请稍后重试');
    }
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
  const button = e.target.closest('[data-action]');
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
  if (busy || modal.open || session) return;
  if (
    e.target instanceof Element &&
    e.target.closest('input, textarea, select, [contenteditable]')
  )
    return;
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
    const call = session;
    const before = performance.now();
    const service = await status();
    if (call && session === call) call.metrics.rtt = performance.now() - before;
    speakerGateAvailable = !!service.speaker_gate;
    availability = !service.ready
      ? '正在准备'
      : service.busy
        ? '模型忙碌'
        : '随时可聊';
    updateBadges();
    return true;
  } catch {
    if (session) session.metrics.rtt = undefined;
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
      initDevices(),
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
    const custom = await library.personas();
    people.push(...custom);
    const defaultId = library.defaultId();
    const index = people.findIndex((p) => p.id === defaultId);
    if (index >= 0) selected = index;
  } catch {
    notice('浏览器存储不可用');
  }
  home();
  portraits.preload(people);
  setInterval(() => {
    if ((page.startsWith('home') || session) && !document.hidden)
      refreshAvailability();
  }, 5000);
}
window.addEventListener('pagehide', () => {
  carousel?.stop();
  portraitObserver?.disconnect();
  gridObserver.disconnect();
  portraits.destroy();
  clearCaptions();
  if (modal.open) modal.close();
  backdropView?.destroy();
  backdropView = null;
  session?.finish();
  pendingReplay?.abort();
});
window.addEventListener('pageshow', (e) => {
  if (e.persisted) location.reload();
});
init();
