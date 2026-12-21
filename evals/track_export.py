"""Bundle sampled frames and the same Studio player for offline review."""
import json
from pathlib import Path

from evals.tracking import DEST,WINDOWS

FRONT = Path(__file__).resolve().parents[1]/'frontend'


def player(data):
    html = (FRONT/'tracking.html').read_text()
    css = (FRONT/'studio/tracking.css').read_text()
    js = (FRONT/'studio/tracking.js').read_text()
    payload = json.dumps(data,separators=(',',':')).replace('<',r'\u003c')
    html = html.replace('<link rel="stylesheet" href="/studio/tracking.css">','<style>'+css+'</style>')
    html = html.replace('<a href="/" aria-label="Return to Studio">‹ Studio</a>','<b>Open Nano Banana</b>')
    html = html.replace('<script type="module" src="/studio/tracking.js"></script>',
        '<script id="samples" type="application/json">'+payload+'</script><script type="module">'+js+'</script>')
    return html.replace('<a href="/geometry.html" id="geometry-link">Geometry</a>', '')


def main():
    data = {key:json.loads((DEST/(key+'.studio.json')).read_text()) for key in WINDOWS}
    (DEST/'review.html').write_text(player(data))


if __name__=='__main__':
    main()
