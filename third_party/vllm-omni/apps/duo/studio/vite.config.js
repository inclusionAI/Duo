import { defineConfig } from 'vite';

export default defineConfig(({ command }) => {
  const config = { base: './' };
  if (command === 'build') return config;

  const target = process.env.DUO_GATEWAY_URL;
  if (!target)
    throw new Error('Set DUO_GATEWAY_URL to the Duo web gateway URL.');

  // Keep the browser's Host and Origin together for the gateway's WebSocket check.
  const proxy = {
    '^/(status|runtime-info|audio-defaults|presets|sync-personas|capture\\.js|catchup\\.js|input_catchup\\.js|video_decoding\\.js)(\\?|$)': { target },
    '/portraits/': { target },
    '/portrait-thumbs/': { target },
    '/recordings': { target },
    '^/ws(\\?|$)': { target, ws: true },
    '/input-credits/': { target, ws: true },
  };
  return { ...config, server: { proxy }, preview: { proxy } };
});
