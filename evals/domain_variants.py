"""Try explicit visual descriptions separately from automatic target selection."""
import json
from PIL import Image, ImageOps
from backend.runtime import _call_regions
from evals.domain_audit import CASES, ROOT, PROBES, spot_checks

VARIANTS = {
    'korean-street-food': ['rice cakes in red sauce','red rice cakes','sliced black sausage','dark sausage slices'],
    'grayscale-city': ['tall column','monument'],
}


def main():
    folder=ROOT/'outputs/domain-variants'
    folder.mkdir(exist_ok=True,parents=True)
    results={}
    for case in CASES:
        key=case['id']
        if key not in VARIANTS:
            continue
        with Image.open(ROOT/case['image']) as image:
            source=ImageOps.exif_transpose(image).convert('RGB')
            source.thumbnail((1280,1280))
        results[key]={}
        for concept in VARIANTS[key]:
            rows=_call_regions(source,case['query'],dict(concept=concept))
            trace=[dict(task='segment '+concept,output=rows,accepted=True)]
            hits=spot_checks(PROBES[key],trace)
            results[key][concept]=dict(proposals=len(rows),hits=[k for k,v in hits.items() if v],
                                       max_score=max((r['score'] for r in rows),default=0))
            (folder/(key+'-'+concept.replace(' ','-')+'.json')).write_text(json.dumps(rows))
            print(key,concept,results[key][concept],flush=True)
    (ROOT/'comparisons/domain-variants.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
