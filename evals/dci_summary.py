"""Generate a readable summary from measured DCI replay results."""
from pathlib import Path
import json
from statistics import mean, median

OUT = Path(__file__).resolve().parents[1]/'comparisons/dci'


def summarize():
    data=json.loads((OUT/'report.json').read_text())
    results=data['results']
    total=len(json.loads((OUT.parents[1]/'evals/domain_examples.json').read_text())['cases'])
    photos=[case for name,case in results.items() if name!='grid' and not name.startswith('washer-tray-')]
    lines=['# Studio replay results','',f"Missing inputs — {len(data['missing'])}",'',
           '## Photo editing','',
           '| Profile | Completed | Object found | Exact initial image | All editing checks | Median tracking error (px) |',
           '|---|---:|---:|---:|---:|---:|']
    for profile in ('compact','samtok'):
        runs=[case[profile] for case in photos if 'checks' in case.get(profile,{})]
        errors=[m['median_error_px'] for r in runs for m in r.get('moves',[]) if m['median_error_px'] is not None]
        ok=sum(all(r['checks'].values()) for r in runs)
        found=sum(r['checks'].get('has_object',False) for r in runs)
        exact=sum(r['checks']['exact_base'] for r in runs)
        lines.append(f'| {profile} | {len(runs)}/{total} | {found} | {exact} | {ok} | {round(median(errors),3) if errors else "—"} |')
    lines.extend(['','Tracking error summarizes per-move medians where corners could be tracked. Photo object identities and counts have no ground truth.','',
                  '## Washer inspection','','| Parts | Profile | Detected | Geometry count | Lowest best IoU | All matched |',
                  '|---:|---|---:|---:|---:|---|'])
    for case in results.values():
        for profile in ('compact','samtok'):
            r=case.get(profile,{}).get('inspection')
            if r:
                lines.append(f"| {r['expected']} | {profile} | {r['predicted']} | {r['geometry_count']} | {min(r['best_mask_iou'])} | {r['one_to_one']} |")
    lines.extend(['','## OCR components',''])
    for profile in ('compact','samtok'):
        r=results.get('grid',{}).get(profile,{})
        if 'labels' not in r:
            continue
        lines.append(f'### [{profile}](grid/{profile}/layers.svg)')
        lines.append('')
        for cell,text in sorted(r['labels'].items()):
            lines.append(f"- [{cell}](grid/{profile}/{cell}-1.svg) — {text} (raw OCR “{r['raw_labels'][cell]}”)")
        lines.append('')
    lines.extend(['## Background reconstruction','','Mean absolute RGB error across photos on withheld pixels. Lower is better.',''])
    if photos:
        for key in photos[0]['mae']:
            lines.append(f"- {key.replace('_',' ')} — {mean(case['mae'][key] for case in photos):.2f}")
    lines.extend(['','## Failed checks and exceptions',''])
    failed=[]
    for name,case in results.items():
        for profile in ('compact','samtok'):
            r=case.get(profile,{})
            failures=[k for k,v in r.get('checks',{}).items() if not v]
            if r.get('error'):
                failures.append(r['error'])
            if not r.get('inspection',{}).get('one_to_one',True):
                failures.append('one-to-one match')
            if failures:
                failed.append(f"- {name} ({profile}) — "+', '.join(failures))
    lines.extend(failed or ['None recorded.'])
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    summarize()
