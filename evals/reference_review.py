"""Build a portable source ledger beside the evaluation frames."""
from html import escape


def review(rows,folder):
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reference frames and provenance</title>
<style>
body{font:16px/1.5 system-ui;color:#eef4ee;background:#101211;margin:3vw auto;max-width:1100px;padding:16px}
section{background:#1c1f1e;border-radius:12px;padding:20px;margin:18px 0;overflow-wrap:anywhere}
a{color:#c2f57e}figure{margin:0}img{display:block;width:100%;max-height:300px;object-fit:contain}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:14px}
small,figcaption{color:#bcc7c1}h2{margin:0;font-size:19px}
</style><h1>Reference frames and provenance</h1><a href="report.json">Open full checksums and metadata</a>''']
    for row in rows:
        result=('Passed' if row['passed'] else 'Failed') if 'passed' in row else row['status']
        parts.append(f"""<section><h2>{escape(row['dataset'])} · {escape(row['local'])}</h2>
        <a href="{escape(row['source'])}">{escape(row['provider'])} source</a> ·
        {escape(row.get('license') or 'License unverified')} · {escape(result)}
        <p>{escape(row['query'])}</p>""")
        if 'answer' in row:
            parts.append(f"<p>{escape(row['model'])} returned <b>{escape(row['answer'])}</b></p>")
        if 'reverse' in row:
            reverse = row['reverse']
            parts.append(f"<p>Reverse playback · frames {reverse['indices']} · {escape(reverse['answer'])} · {'Passed' if reverse['passed'] else 'Failed'}</p>")
        parts.append('<div>')
        for f in row.get('samples',[]):
            parts.append(f"""<figure><img src="{f['file']}" alt="Frame {f['index']}">
            <figcaption>Frame {f['index']} · {f['seconds']:g} s</figcaption></figure>""")
        parts.append('</div>')
        if 'url' in row:
            parts.append(f"""<p><a href="{escape(row['url'])}">Pinned video file</a></p>
            <small>{escape(row['url'])}</small>""")
        parts.append('</section>')
    (folder/'index.html').write_text('\n'.join(parts)+'</html>')
