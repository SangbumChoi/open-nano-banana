const shapes = {
  chevron:'M6 9l6 6 6-6',
  undo:'M9 4 3 10l6 6 M4 10h10a6 6 0 0 1 0 12',
  redo:'M15 4l6 6-6 6 M20 10H10a6 6 0 0 0 0 12',
  upload:'M12 15V3 M7 8l5-5 5 5 M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  download:'M12 3v12 M7 10l5 5 5-5 M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  cursor:'M4 3l16 9-7 1.5L9 20z',
  hand:'M8 12V5a1.6 1.6 0 0 1 3.2 0v6-8a1.6 1.6 0 0 1 3.2 0v8-6a1.6 1.6 0 0 1 3.2 0v7-4a1.6 1.6 0 0 1 3.2 0v6c0 9-10 10-13.5 5l-4.7-6.5C1 10 3.6 9 5 10.5L8 14',
  type:'M4 7V4h16v3M12 4v16M8 20h8',
  compare:'M12 2v20M8 5H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h3M16 5h3a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-3',
  fit:'M3 9V4h5M16 4h5v5M21 15v5h-5M8 20H3v-5',
  minus:'M5 12h14', plus:'M5 12h14M12 5v14', x:'M6 6l12 12M6 18 18 6',
  up:'M12 20V4M5 11l7-7 7 7',
  layers:'m12 2 10 5-10 5L2 7z M2 12l10 5 10-5M2 17l10 5 10-5',
  sliders:'M3 6h4m4 0h10M3 12h11m4 0h3M3 18h5m4 0h9M11 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M12 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  reset:'M3 4v6h6M4 9a8.5 8.5 0 1 1 1 8',
  eye:'M2 12Q12-4 22 12 12 28 2 12z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  hidden:'M3 3l18 18M9 5q7-2 13 7l-3 4M5 8l-3 4q5 9 13 6',
  sparkle:'M10 4c1.2 6.2 2.8 8 8.5 9.5C12.8 15 11.2 17 10 22c-1.4-5-2.8-7-8.5-8.5C7 12 8.6 10 10 4zM19 2v6m-3-3h6',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6m0-10v.2',
  copy:'M8 8h13v13H8zM16 5V3H3v13h2',
  trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  forward:'M5 5h14M12 21V9m-5 5 5-5 5 5',
  back:'M5 19h14M12 3v12m-5-5 5 5 5-5',
  image:'M3 4h18v16H3zM3 17l5-5 3 3 5-6 5 6M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
  activity:'M2 12h5l3-9 4 18 3-9h5',
  cut:'M9 3H3v6m12-6h6v6M9 21H3v-6m12 6h6v-6M8 8h8v8H8z',
  scan:'M8 3H4v5m12-5h4v5M8 21H4v-5m12 5h4v-5M2 12h20',
  monitor:'M3 4h18v13H3zM12 17v4m-4 0h8',
}
export function icon(name) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75"><path d="'+shapes[name]+'"/></svg>'
}
document.querySelectorAll('[data-icon]').forEach(el => {el.innerHTML=icon(el.dataset.icon)})
