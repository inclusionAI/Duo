# Duo Studio

Studio is an optional Chinese-language browser client for live Duo calls.
It runs alongside the [Duo web demo](../README.md) and uses the same gateway.
The original demo remains available at the gateway URL.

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
- Preview devices locally before calling. In split view, **CC** toggles captions
  when the engine emits input and output transcripts.
- The gateway automatically records live calls. Anyone who can reach the
  gateway can access recordings. Use it only in a trusted environment.
- Custom roles, preferences and the replay index are local to this browser
  origin. Removing an entry leaves the gateway files intact. Once processing
  finishes, replay or download the comparison, output and input MP4s as a ZIP.

## Static hosting

Serve `dist/` at a dedicated origin or a path ending in `/`. Forward the
following routes under the same prefix to the gateway root, stripping the
prefix and preserving the browser's Host and Origin for WebSocket checks.

- HTTP: `status`, `presets`, `portraits/`, `capture.js`, `video_decoding.js`
  and `recordings/` (including HEAD and byte ranges).
- WebSocket: `ws` and `input-credits/`, including query strings and upgrades.

Serve the capture worklet and decoder from the same gateway as the call.
