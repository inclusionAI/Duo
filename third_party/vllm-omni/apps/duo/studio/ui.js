import { portraitData } from './service.js';
import { CallMedia, deviceError } from './media.js';

export const modal = document.querySelector('#modal');
const paths = {
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  focus: 'M7 4h10v16H7z M3 8v8 M21 8v8',
  history: 'M3 4v6h6 M3 10a9 9 0 1 1 1 7 M12 7v5l3 2',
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
export const logo = `
<span class="logo" aria-label="Duo">
  <svg viewBox="0 0 54 34" aria-hidden="true">
    <path fill="#fff" d="M18 1C7-1 1 7 1 17s7 17 16 16c5 0 8-3 6-6s-10-4-10-10S24 10 24 6c0-3-2-5-6-5Z"/>
    <path fill="#48a69e" d="M35 1c11-2 18 6 18 16s-7 17-17 16c-5 0-8-3-6-6s10-4 10-10S29 10 29 6c0-3 2-5 6-5Z"/>
  </svg>Duo
</span>`;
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
export const thumb = (p) =>
  `<img alt="${escape(p.name)}" src="${escape(p.image)}">`;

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
}
export const meter =
  '<span class="meter" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>';

export function showLevels(mic, role) {
  document.body.style.setProperty('--mic', mic);
  document.body.style.setProperty('--voice', role);
}

export async function devicesDialog(call) {
  if (!call) showLevels(0, 0);
  const media =
    call?.media ??
    new CallMedia((message) => {
      modal.close();
      notice(message);
    });
  dialog(`<section class="devices">
    <h2>音视频设置</h2>
    <div class="preview"><video autoplay playsinline muted></video>
      <span>${call ? '通话继续中' : '本机预览 · 不上传'}</span>
    </div>
    <p role="status">正在获取设备权限…</p>
    <fieldset disabled>
      <label>摄像头<select name="video"></select></label>
      <label>麦克风 ${meter}<select name="audio"></select></label>
      <label class="volume">通话音量<input type="range" min="0" max="100"><output></output></label>
      <label class="mirrorOption"><input type="checkbox">镜像预览<small>仅影响本机显示</small></label>
    </fieldset>
    ${btn('dismiss', '完成', 'primary')}
  </section>`);
  const panel = modal.querySelector('.devices');
  const video = panel.querySelector('video');
  const message = panel.querySelector('p');
  const controls = panel.querySelector('fieldset');
  const slider = panel.querySelector('[type=range]');
  const mirror = panel.querySelector('[type=checkbox]');
  const syncVideo = () => {
    if (modal.open && panel.isConnected)
      video.srcObject = media.video.srcObject;
    video.classList.toggle('mirror', media.mirror);
  };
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
    mirror.checked = media.mirror;
    mirror.onchange = () => {
      media.setMirror(mirror.checked);
      syncVideo();
    };
    const output = panel.querySelector('output');
    slider.value = Math.round(media.volume * 100);
    output.textContent = slider.value + '%';
    slider.oninput = () => {
      media.setVolume(slider.valueAsNumber / 100);
      output.textContent = slider.value + '%';
    };
    message.textContent = '';
    controls.disabled = false;
    controls.onchange = async ({ target }) => {
      if (target.tagName !== 'SELECT') return;
      controls.disabled = true;
      message.textContent = '正在切换…';
      try {
        await media.select(target.name, target.value);
        syncVideo();
        message.textContent = '';
      } catch (err) {
        message.textContent = deviceError(err);
      } finally {
        controls.disabled = false;
        refresh();
      }
    };
  } catch (err) {
    if (!call) media.close();
    message.textContent = deviceError(err);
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
          ${thumb(example)}<span>${icon('plus')}</span>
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
