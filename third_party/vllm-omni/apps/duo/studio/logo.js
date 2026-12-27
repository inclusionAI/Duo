export const LOGO_ACTION = 'focusHome';

export const logoMark = `<svg class="logoMark" viewBox="0 0 54 34" aria-hidden="true" focusable="false">
  <path fill="#fff" d="M18 1C7-1 1 7 1 17s7 17 16 16c5 0 8-3 6-6s-10-4-10-10S24 10 24 6c0-3-2-5-6-5Z"/>
  <path fill="#48a69e" d="M35 1c11-2 18 6 18 16s-7 17-17 16c-5 0-8-3-6-6s10-4 10-10S29 10 29 6c0-3 2-5 6-5Z"/>
</svg>`;

export const logoWordmark = `<svg class="logoWordmark" viewBox="0 0 69.5 34" aria-hidden="true" focusable="false">
  <path fill="currentColor" fill-rule="evenodd" d="M0.5 6.3C0.5 4.7 1.8 3.4 3.4 3.4H10.3C17.89 3.4 23.5 8.92 23.5 16.4C23.5 23.88 17.89 29.4 10.3 29.4H3.4C1.8 29.4 0.5 28.1 0.5 26.5V6.3ZM6.3 10.1V22.7C6.3 23.47 6.93 24.1 7.7 24.1H10.2C14.51 24.1 17.7 20.83 17.7 16.4C17.7 11.97 14.51 8.7 10.2 8.7H7.7C6.93 8.7 6.3 9.33 6.3 10.1Z"/>
  <path fill="currentColor" d="M25.3 12.25C25.3 10.68 26.58 9.4 28.15 9.4C29.72 9.4 31 10.68 31 12.25V20.2C31 22.85 32.85 24.7 35.4 24.7C38.05 24.7 40 22.7 40 20V12.25C40 10.68 41.28 9.4 42.85 9.4C44.42 9.4 45.7 10.68 45.7 12.25V26.65C45.7 28.18 44.45 29.4 42.9 29.4C41.65 29.4 40.62 28.65 40.25 27.65C40.1 27.3 39.8 27.38 39.42 27.8C38.22 29.15 36.35 30 33.9 30C28.95 30 25.3 25.92 25.3 20.4V12.25Z"/>
  <path fill="currentColor" fill-rule="evenodd" d="M58.5 8.8C64.41 8.8 68.9 13.38 68.9 19.4C68.9 25.42 64.41 30 58.5 30C52.59 30 48.1 25.42 48.1 19.4C48.1 13.38 52.59 8.8 58.5 8.8ZM58.5 14.05C55.89 14.05 53.9 16.36 53.9 19.4C53.9 22.44 55.89 24.75 58.5 24.75C61.11 24.75 63.1 22.44 63.1 19.4C63.1 16.36 61.11 14.05 58.5 14.05Z"/>
</svg>`;

export function renderLogo({
  action = LOGO_ACTION,
  label = 'Duo，返回聚焦首页',
  className = '',
} = {}) {
  const cls = className ? `logo ${className}` : 'logo';
  return `<button type="button" data-action="${action}" class="${cls}" aria-label="${label}">${logoMark}${logoWordmark}</button>`;
}

export const logo = renderLogo();
