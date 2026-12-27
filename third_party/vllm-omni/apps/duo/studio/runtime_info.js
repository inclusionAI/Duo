import { gatewayUrl } from './service.js';
import { captureSpec } from './live.js';
import { ASR_PRESET_OPTIONS, deviceSnapshot } from './media.js';

export const groups = {
  service: ['服务身份与运行状态', {
    commit: 'Commit', branch: '分支', dirty_tracked: '工作树有改动',
    record_id: '任务 ID', release_name: '发布名', vllm_version: 'vLLM 版本',
    host: '主机名', pod_ip: 'Pod IP', web_port: '网关端口', backend_port: '引擎端口',
    started_at: '网关启动时间', ready: '就绪', busy: '忙碌', speaker_gate: 'CAM++',
    input_asr: '实时 ASR', file_asr: '文件 ASR',
  }],
  intent: ['Intent · Stage 1', {
    adapter_path: '权重', model: '基座模型', dtype: '精度', tensor_parallel_size: '张量并行度',
    c2_adapter_path: 'C2 权重', c2_clock_off: 'C2 关闭时间坐标', max_pixels: '协议像素上限',
    max_model_len: '最大上下文长度', intent_window_tokens: '滑动窗口（token）',
    intent_system_prompt_version: '系统提示词版本', conditioning_profile: '条件配置',
    wait_for_user_speech: '等待用户说话', wait_until_first_utterance_complete: '等待首句结束',
    strip_trailing_period: '去掉句末句号', temperature: '采样温度', max_tokens: '最大输出 token',
    intent_output_repeat_penalty: '输出重复惩罚', intent_spoken_repetition_penalty: '已说内容重复惩罚',
    intent_question_speak_bias: '问句发言偏置', intent_blank_wait_threshold: '空白等待阈值',
  }],
  realization: ['Realization · Stage 2', {
    adapter_path: '权重', checkpoint_id: 'Checkpoint ID', adapter_format: 'LoRA 格式',
    rank: 'LoRA rank', alpha: 'LoRA alpha', model: '基座模型', dtype: '精度', fp8_gemm: 'FP8 GEMM',
    tensor_parallel_size: '张量并行度', sampling_stage: '采样阶段', num_inference_steps: '扩散步数',
    flow_shift: 'Flow shift', seed: '随机种子', realization_rope: 'RoPE',
    realization_conditioning: '条件模式', first_gen_ref_chunks: '锚点块数',
    kv_reset_chunks: 'KV 重置间隔（块）', reference_window_chunks: '参考窗口（块）',
    realization_scheduling: '调度策略', realization_joint_execution: '联合执行',
    defer_clean_until_codec: '延迟清理至解码', realization_early_codec_dispatch: '提前派发解码',
    latent_stream: 'Latent 流式输出',
  }],
  codec: ['Codec · Stage 3', {
    decode_backend: '解码后端', codec_mode: '编解码模式', width: '分辨率', height: '',
    dtype: '精度', tensor_parallel_size: '张量并行度',
  }],
  asr: ['ASR · Stage 0', {
    model: '模型', asr_mode: '识别模式', asr_scheduling: '调度策略',
    asr_overlap_previous_chunk: '重叠上一块', dtype: '精度', temperature: '采样温度',
    max_tokens: '最大输出 token', repetition_penalty: '重复惩罚', asr_language_bias: '语种偏置',
  }],
  frontend: ['前端配置与当前会话', {
    seed: '生成种子（Seed）', gateEnabled: '静音门限', gateDb: '门限值', speakerMode: '实时收音模式',
    asrPreset: 'ASR 策略',
    speakerGateAvailable: 'CAM++ 可用', noiseSuppression: '浏览器降噪',
    echoCancellation: '回声消除', autoGainControl: '自动增益', volume: '通话音量',
    mirror: '镜像预览', camera: '摄像头', microphone: '麦克风', captionsEnabled: '双向字幕',
    fps: '采集帧率', framesPerBlock: '每块帧数', pcmRate: 'PCM 采样率',
    h264Hardware: 'H.264 硬解支持', silentQueueLimit: '丢弃积压静音块',
  }],
};

const callLabels = {
  role: '当前角色', seed: '本次通话种子', activeSpeakerMode: '实际收音模式', activeAsrPreset: '实际 ASR 策略', layout: '通话布局',
  h264: 'H.264', binary: '二进制传输', latent: 'Latent 分片', credits: '输入额度通道',
  rtt: '往返延迟', recordingId: '录制 ID',
};

export function shortPath(path) {
  const parts = path.split('/').filter(Boolean).map((s) => s.replace(/^@/, ''));
  if (parts.length > 2 && parts.at(-1) === 'adapter.safetensors') parts.pop();
  if (parts.at(-2) === 'checkpoints') parts.splice(-2, 1);
  return parts.slice(-2).join(' / ') || path;
}

const modes = { raw: '原始收音', auto: 'CAM++ · 免注册', enroll: 'CAM++ · 预注册' };
const asrPresetLabels = Object.fromEntries(
  ASR_PRESET_OPTIONS.map(({ id, label }) => [id, label]),
);

function format(key, value, group) {
  if (value == null || value === '') return '—';
  switch (key) {
    case 'c2_adapter_path':
    case 'adapter_path':
    case 'model': return shortPath(value);
    case 'commit': return value.slice(0, 7);
    case 'started_at': return new Date(value).toLocaleString('zh-CN', { hour12: false });
    case 'width': return group.height == null ? '—' : `${value} × ${group.height}`;
    case 'speakerMode':
    case 'activeSpeakerMode': return modes[value] ?? value;
    case 'asrPreset':
    case 'activeAsrPreset': return asrPresetLabels[value] ?? value;
    case 'gateDb': return value + ' dBFS';
    case 'volume': return Number((value * 100).toPrecision(15)) + '%';
    case 'pcmRate': return value / 1000 + ' kHz';
    case 'fps': return value + ' fps';
    case 'framesPerBlock': return value + ' 帧';
    case 'silentQueueLimit': return '队列 > ' + value;
    case 'rtt': return Number.isFinite(Number(value)) ? Number(value).toFixed(1) + ' ms' : '—';
    case 'h264Hardware': return value ? '支持' : '不支持';
    case 'ready':
    case 'busy':
    case 'dirty_tracked':
    case 'speakerGateAvailable': return value ? '是' : '否';
  }
  if (typeof value === 'boolean') return value ? '开' : '关';
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

export function rows(name, data) {
  const fields = Object.entries(groups[name][1]);
  const result = fields
    .filter(([key, label]) => label && (key !== 'dirty_tracked' || data[key]))
    .map(([key, label]) => ({
      label, value: format(key, data[key], data),
      title: ['commit', 'adapter_path', 'c2_adapter_path', 'model', 'started_at'].includes(key) ? data[key] : null,
      override: name === 'frontend' && data.overrides.includes(key),
    }));
  for (const [label, value] of Object.entries(data.extra ?? {}))
    result.push({ label, value: format('', value) });
  if (data.call) {
    for (const [key, label] of Object.entries(callLabels))
      result.push({ label, value: format(key, data.call[key]) });
  }
  return result;
}

export async function frontendSnapshot({ session, layout, captionsEnabled, speakerGateAvailable }) {
  const [settings, h264Hardware] = await Promise.all([
    deviceSnapshot(session?.media),
    hardwareSupport(),
  ]);
  const result = {
    ...settings, ...captureSpec, h264Hardware, speakerGateAvailable,
    captionsEnabled: captionsEnabled && !session?.developer,
  };
  if (session) {
    result.call = {
      role: session.person.name, seed: session.seed, activeSpeakerMode: session.activeSpeakerMode,
      activeAsrPreset: session.activeAsrPreset ?? null, layout,
      h264: session.transport?.h264 ?? null, binary: session.transport?.binary ?? null,
      latent: session.transport?.latent ?? null,
      credits: session.record ? session.credits?.readyState === WebSocket.OPEN : null,
      rtt: session.metrics.rtt ?? null, recordingId: session.record?.id ?? null,
    };
  }
  return result;
}

// Query support separately from the call's ordinary H.264 decoder check.
async function hardwareSupport() {
  try {
    const config = { codec: 'avc1.42c01f', hardwareAcceleration: 'prefer-hardware' };
    return (await VideoDecoder.isConfigSupported(config)).supported;
  } catch {
    return null;
  }
}

export async function loadRuntime(frontend) {
  let message = '';
  const data = {};
  try {
    const response = await fetch(gatewayUrl('runtime-info'), {
      cache: 'no-store', signal: AbortSignal.timeout(6000),
    });
    if (response.status === 404) message = '当前后端未提供运行参数接口（旧版网关）';
    else {
      if (!response.ok) throw Error();
      const backend = await response.json();
      for (const [name, [, labels]] of Object.entries(groups)) {
        if (name === 'frontend') continue;
        const source = backend[name];
        data[name] = Object.fromEntries(Object.keys(labels).map((k) => [k, source[k] ?? null]));
        if ((name === 'intent' || name === 'asr') && Object.keys(source.extra ?? {}).length)
          data[name].extra = source.extra;
      }
    }
  } catch {
    message = '无法获取后端运行参数，请检查连接后刷新重试';
  }
  const local = await frontend;
  if (data.service?.speaker_gate != null) local.speakerGateAvailable = data.service.speaker_gate;
  return { data: { ...(message ? {} : data), frontend: local }, message };
}
