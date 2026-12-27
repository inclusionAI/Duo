# Duo Studio

Studio is an optional Chinese-language browser client for live Duo calls.
It runs alongside the [Duo web demo](../README.md) and uses the same gateway.
Set `DUO_STUDIO_DIR` to the absolute path to the Vite build before starting
the gateway to serve Studio at `/` and the original demo at `/classic.html`.
With this variable unset, the original demo remains at `/`.

## Run locally

Start the Duo runtime and web gateway as described in the [setup guide](../README.md).
Wait for the gateway to report `ready` at `/status`. Use Node.js 22.12+ and
npm in this directory.

```sh
npm ci
export DUO_GATEWAY_URL=http://localhost:18080
npm run dev
```

Open the URL printed by Vite in a recent browser with camera and microphone
access. Use localhost or HTTPS. The example uses the gateway's default port.
Set `DUO_GATEWAY_URL` to the gateway origin for your runtime, without credentials.
Only the development and preview servers read this variable.

To check the production build, run `npm run build` and then `npm run preview`
in the same shell. Building requires no running gateway.

## Use and storage

- Choose a gateway preset or create a role from a photo. Built-in roles reuse
  the gateway's prepared references. Custom images are sent when starting a call.
- Open 运行参数 next to the device settings on the home or call screen.
  Opening or refreshing reads `GET /runtime-info` and snapshots local settings.
  JSON includes only the displayed parameter groups. Transport values reflect
  received media and stay unknown until the first packet. Older gateways show
  local settings only. Model paths and Pod details are visible to Studio users.
- Preview devices locally before calling. Both call views share recording controls.
- In focus view, 开始面对面 keeps your video inside the role frame. 开始通话
  opens the full call screen, as do grid calls, replays via 再聊一次 and redials.
- Full-screen calls start in split view with 开发者模式 showing tokens for
  both sides. Turn it off to use **CC** for captions when transcripts are
  available. Leaving split view also turns off developer mode.
- Hang up to discard a call, or hang up and save to keep it. Changing the
  focused role during a call discards it. Disconnects default to saving.
- Custom roles and personal preferences are local to this browser. Anyone can
  use 设为默认 to publish the current audio and video preferences for new
  visitors. 恢复默认 reloads those settings without changing device IDs. Replay history
  comes from the gateway. Anyone with access to this service can view and
  delete its shared recordings. Restrict access to trusted users.
- In 音视频设置, enter a generation seed (0–4294967295, initially 42) or
  choose 随机. The seed is saved locally and included in 设为默认. Each
  call keeps its starting seed, even if you use 恢复默认 during the call.
  Check 运行参数 for both the preference and the current call's seed.
- Replay supports the comparison, either source, or synchronized picture
  in picture. Downloads include the available MP4 tracks.

## Static hosting

Serve `dist/` at a dedicated origin or a path ending in `/`. Forward the
following routes under the same prefix to the gateway root, stripping the
prefix and preserving the browser's Host and Origin for WebSocket checks.

- HTTP: `audio-defaults` (GET and POST), `status`, `runtime-info`, `presets`, `sync-personas` (POST), `portraits/`, `capture.js`, `video_decoding.js`,
  `catchup.js`, `input_catchup.js`,
  `portrait-thumbs/`, `recordings` and `recordings/` (including PUT, DELETE, HEAD and byte ranges).
- WebSocket: `ws` and `input-credits/`, including query strings and upgrades.

Serve the capture worklet, decoder and both Classic catch-up scripts from the
same gateway as the call. Catch-up runs automatically. After the first input
block, wait for the first rendered frame before speaking. The device panel offers a
noise gate in all microphone modes. It starts enabled at −40 dBFS. CAM++ receives zeroed audio for retained silent blocks. The call details show playback speed and catch-up counts. Per-block
timing and queue counters are sent to the gateway as `demo.client_stats`.
