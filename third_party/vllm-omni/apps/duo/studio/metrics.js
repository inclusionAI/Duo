// Keep separate windows for displayed chunks and displayed packets.
const limit = 60;
const timingGroups = [
  {
    className: 'statsOverall',
    rows: [{ key: 'latency', label: '通话延迟' }],
  },
  {
    className: 'statsStages',
    title: '延迟明细',
    hint: '当前列各项之和约等于通话延迟',
    rows: [
      { key: 'post', label: '后处理' },
      { key: 'network', label: '网络' },
      { key: 'server', label: '服务端' },
      { key: 'decode', label: '解码' },
      { key: 'wait', label: '等待显示' },
    ],
  },
  {
    className: 'statsServer',
    title: '服务端耗时',
    hint: '当前帧和转码按分片统计，各项可能重叠',
    rows: [
      { key: 'realization', label: 'Realization' },
      { key: 'codecFirst', label: 'Codec 首帧' },
      { key: 'codecSlice', label: 'Codec 当前帧', perSlice: true },
      { key: 'codecWhole', label: 'Codec 整块' },
      { key: 'encode', label: 'H.264 转码等处理', perSlice: true },
    ],
  },
];
const bufferFields = [
  ['queue', '等待发送'],
  ['inflight', '已发未返回'],
  ['playQueue', '播放队列'],
  ['buffer', '播放缓冲'],
  ['rate', '播放倍速'],
  ['catchup', '输入追赶'],
  ['dropped', '已跳过静音'],
];
const networkFields = [
  ['up', '上传速度'],
  ['down', '下载速度'],
  ['rtt', '网络往返 (RTT)'],
];
const ms = (n) => (Number.isFinite(n) ? Math.round(n) : '—');
const formatNum = (n, digits = 0, unit = '') =>
  Number.isFinite(n)
    ? `${digits ? n.toFixed(digits) : Math.round(n)}${unit}`
    : '—';
function span(meta, start, end) {
  const a = meta?.[start],
    b = meta?.[end];
  if (Number.isFinite(a) && Number.isFinite(b) && b >= a) return (b - a) / 1e6;
}
export function sliceTiming({ timings, latent_index }) {
  return {
    codecSlice: latent_index == null
      ? undefined
      : span(timings?.codec, 'codec_slice_started_ns', 'codec_encoded_finished_ns'),
    encode: timings?.gateway_encode_ms,
  };
}
function remember(history, row) {
  history.push(row);
  if (history.length > limit) history.shift();
}
function numbers(samples, key) {
  const vals = samples
    .map((row) => row[key])
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const at = (q) => vals[Math.ceil(vals.length * q) - 1];
  return [at(0.5), at(0.95), vals.reduce((a, b) => a + b, 0) / vals.length];
}
export class CallMetrics {
  start = performance.now();
  pending = new Map();
  history = [];
  sliceHistory = [];
  up = 0;
  down = 0;
  dropped = 0;
  inputCatchups = 0;
  playbackRate = 1;
  painted = 0;
  commit(index, sample) {
    this.pending.set(index, sample);
    if (this.pending.size > 16)
      this.pending.delete(this.pending.keys().next().value);
  }
  receive({ chunk_index, latent_index, timings }, arrival) {
    const sample = this.pending.get(chunk_index);
    this.pending.delete(chunk_index);
    if (!sample) return;
    const real = (meta) =>
      span(
        meta,
        'realization_prepare_started_ns',
        'realization_state_monotonic_ns',
      );
    // Subtract durations only. Browser and gateway clocks have different origins.
    const gatewayMs = span(
      timings,
      'gateway_commit_received_ns',
      'gateway_send_ready_ns',
    );
    const roundTrip = arrival - sample.commit;
    if (Number.isFinite(gatewayMs) && gatewayMs <= roundTrip) {
      sample.gatewayMs = gatewayMs;
      sample.networkMs = roundTrip - gatewayMs;
    }
    sample.row = {
      realization: real(timings?.realization_latent) ?? real(timings?.realization_clean),
      codecFirst: latent_index === 0
        ? span(timings?.codec, 'codec_started_ns', 'codec_finished_ns')
        : undefined,
    };
    sample.arrival = arrival;
    return sample;
  }
  complete(sample, { timings }) {
    if (!sample) return;
    // The final packet may arrive before or after the first frame is painted.
    // Update the same row in either case, even when another chunk is playing.
    sample.row.codecWhole = span(
      timings?.codec, 'codec_started_ns', 'codec_encoded_finished_ns',
    );
    if (sample.row === this.latest) this.updateTimings?.();
  }
  draw(cue, call, slice) {
    this.painted++;
    if (!cue.drawn) this.displayChunk(cue, call);
    if (slice && slice === this.latestSlice) return;
    this.latestSlice = slice;
    if (slice && !cue.warmup) remember(this.sliceHistory, slice);
    this.updateTimings?.();
  }
  displayChunk(cue, call) {
    cue.drawn = true;
    const now = performance.now();
    cue.warmup = this.first == null;
    if (cue.warmup) this.first = now - this.start;
    if (!cue.sample) {
      this.latest = undefined;
      return;
    }
    const { capture, ready, commit, arrival, decoded, networkMs, gatewayMs, row } =
      cue.sample;
    // Capture callbacks can run ahead of the media clock. Keep the original
    // round trip in the log, but clip the displayed stages to the logical end.
    const [post, received, prepared, latency] = [commit, arrival, decoded, now].map(
      (t) => Math.max(0, t - ready),
    );
    const transport = received - post;
    const server = gatewayMs == null ? undefined : Math.min(gatewayMs, transport);
    this.latest = Object.assign(row, {
      latency, post, transport, server,
      network: server == null ? undefined : transport - server,
      decode: prepared - received,
      wait: latency - prepared,
    });
    this.playbackRate = cue.rate;
    call.send({
      type: 'demo.client_stats',
      block: cue.index,
      display_latency_ms: Math.round(latency),
      capture_duration_ms: Math.round(ready - capture),
      ready_to_submit_ms: Math.round(post),
      gateway_processing_ms: gatewayMs == null ? undefined : Math.round(gatewayMs),
      network_proxy_ms: networkMs == null ? undefined : Math.round(networkMs),
      playback_buffer_ms: Math.round(
        Math.max(0, call.playEnd - call.media.ctx.currentTime) * 1000,
      ),
      input_queue_blocks: call.queue.length,
      input_inflight_blocks: call.sent - call.received,
      submit_to_receive_ms: Math.round(arrival - commit),
      capture_to_submit_ms: Math.round(commit - capture),
      receive_to_display_ms: Math.round(now - arrival),
      scheduled_play_wait_ms: Math.round(cue.wait * 1000),
      input_catchup_blocks: this.inputCatchups,
      dropped_silent_inputs: this.dropped,
      playback_rate: cue.rate,
    });
    if (!cue.warmup) remember(this.history, row);
  }
  mount(header, call) {
    const root = (this.root = document.createElement('section'));
    root.className = 'callMetrics';
    const tableBodies = timingGroups
      .map((group) => {
        const headerRow = group.title
          ? `<tr class="statsSectionRow"><th colspan="5"><div class="statsGroupHead"><span class="statsGroupTitle">${group.title}</span><span class="statsGroupHint">${group.hint}</span></div></th></tr>`
          : '';
        const rows = group.rows
          .map(
            (row) =>
              `<tr data-metric="${row.key}"><th>${row.label}</th><td>—</td><td>—</td><td>—</td><td>—</td></tr>`,
          )
          .join('');
        return `<tbody class="${group.className}">${headerRow}${rows}</tbody>`;
      })
      .join('');
    const fields = (items, className) =>
      items
        .map(
          ([key, label]) =>
            `<div class="${className}"><dt>${label}</dt><dd data-stat="${key}">—</dd></div>`,
        )
        .join('');
    root.innerHTML = `<button aria-expanded="false" aria-controls="callStats"></button>
      <section id="callStats" hidden>
        <div class="statsTop">
          <strong>通话详情</strong>
          <span>呼叫到首帧 <strong class="first">—</strong></span>
        </div>
        <table>
          <thead><tr><th>耗时（毫秒）</th><th>当前</th><th title="一半情况不超过该耗时">中位数</th><th title="95% 的情况不超过该耗时">95% 不超过</th><th>平均</th></tr></thead>
          ${tableBodies}
        </table>
        <div class="statsBlock">
          <div class="statsGroupHead"><span class="statsGroupTitle">缓冲与追赶</span><span class="statsGroupHint">每块输出 17 帧，约 0.71 秒</span></div>
          <dl class="statsGrid">${fields(bufferFields, 'statsItem')}</dl>
        </div>
        <div class="statsBlock">
          <div class="statsGroupHead"><span class="statsGroupTitle">网络状况</span><span class="statsGroupHint">通话主连接</span></div>
          <dl class="statsList">${fields(networkFields, 'statsRow')}</dl>
          <p class="statsFoot">RTT 用状态查询估算，包含代理和服务处理时间。</p>
        </div>
      </section>`;
    const button = root.querySelector('button'),
      panel = root.querySelector('#callStats'),
      firstEl = panel.querySelector('.first'),
      stagesHint = panel.querySelector('.statsStages .statsGroupHint');
    const defaultHint = stagesHint.textContent;
    const metricCells = timingGroups.flatMap(({ rows }) =>
      rows.map(({ key, perSlice }) => ({
        key, perSlice, cells: panel.querySelector(`tr[data-metric="${key}"]`).cells,
      })),
    );
    const statEls = Object.fromEntries(
      Array.from(panel.querySelectorAll('[data-stat]'), (el) => [
        el.dataset.stat,
        el,
      ]),
    );
    const show = (open) => {
      panel.hidden = !open;
      button.setAttribute('aria-expanded', String(open));
      if (open) renderDetails();
    };
    this.updateTimings = () => {
      if (panel.hidden) return;
      firstEl.textContent = formatNum(this.first, 0, ' ms');
      stagesHint.textContent = this.latest && this.latest.server == null
        ? `网关未拆分，网络与服务端合计 ${ms(this.latest.transport)} ms`
        : defaultHint;
      for (const { key, perSlice, cells } of metricCells) {
        const current = perSlice ? this.latestSlice : this.latest;
        const history = perSlice ? this.sliceHistory : this.history;
        const values = [current?.[key], ...numbers(history, key)];
        values.forEach((value, k) => (cells[k + 1].textContent = ms(value)));
      }
    };
    const renderDetails = () => {
      this.updateTimings();
      const seconds = Math.max(
        0,
        call.playEnd - (call.media?.ctx?.currentTime || 0),
      );
      const waiting = new Set((call.frames || []).map((f) => f.cue)).size;
      statEls.queue.textContent = formatNum(call.queue?.length, 0, ' 块');
      statEls.inflight.textContent = formatNum(
        call.sent - call.received,
        0,
        ' 块',
      );
      statEls.playQueue.textContent = formatNum(waiting, 0, ' 块');
      statEls.buffer.textContent = formatNum(seconds, 2, ' 秒');
      statEls.rate.textContent = formatNum(this.playbackRate, 2, '×');
      statEls.catchup.textContent = formatNum(this.inputCatchups, 0, ' 块');
      statEls.dropped.textContent = formatNum(this.dropped, 0, ' 块');
      statEls.up.textContent = this.upRate ?? '—';
      statEls.down.textContent = this.downRate ?? '—';
      statEls.rtt.textContent = formatNum(this.rtt, 0, ' ms');
    };
    let last = this.start,
      up = 0,
      down = 0,
      frames = 0;
    const refresh = () => {
      const now = performance.now(),
        dt = Math.max(1, now - last);
      const rate = (bytes, prev) =>
        Number.isFinite(bytes) && Number.isFinite(prev)
          ? (((bytes - prev) * 0.008) / dt).toFixed(2) +
            ' Mbps · 累计 ' +
            (bytes / 1e6).toFixed(2) +
            ' MB'
          : '—';
      this.upRate = rate(this.up, up);
      this.downRate = rate(this.down, down);
      const fps = Math.round(((this.painted - frames) * 1000) / dt);
      button.textContent = `延迟 ${ms(this.latest?.latency)} ms · RTT ≈${ms(this.rtt)} ms · ${fps} FPS`;
      last = now;
      up = this.up;
      down = this.down;
      frames = this.painted;
      if (!panel.hidden) renderDetails();
    };
    root.onpointerenter = (e) => {
      if (e.pointerType === 'mouse') show(true);
    };
    root.onpointerleave = (e) => {
      if (e.pointerType === 'mouse') show(false);
    };
    button.onfocus = () => {
      if (button.matches(':focus-visible')) show(true);
    };
    button.onclick = (e) => show(e.pointerType === 'mouse' || panel.hidden);
    root.onfocusout = (e) => {
      if (!root.contains(e.relatedTarget)) show(false);
    };
    root.onkeydown = (e) => {
      if (e.key === 'Escape') show(false);
    };
    this.dismiss = (e) => {
      if (!panel.hidden && !root.contains(e.target)) show(false);
    };
    document.addEventListener('pointerdown', this.dismiss);
    header.append(root);
    refresh();
    this.timer = setInterval(refresh, 1000);
  }
  close() {
    clearInterval(this.timer);
    document.removeEventListener('pointerdown', this.dismiss);
    this.root?.remove();
    this.updateTimings = null;
    this.pending.clear();
  }
}
