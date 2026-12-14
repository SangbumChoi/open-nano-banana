"""Compare real SAMTok and compact outputs. Failures stay in the report."""
import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
import requests
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'comparisons/samtok'
API='http://127.0.0.1:8000'


def run_case(profile,name,image,query,checks):
    blob=io.BytesIO();image.save(blob,format='PNG')
    start=time.monotonic()
    response=requests.post(API+'/run',data={'query':query,'profile':profile},
        files={'image':(name+'.png',blob.getvalue(),'image/png')},timeout=600)
    response.raise_for_status();result=response.json()
    record={'profile':profile,'case':name,'query':query,'wall_seconds':round(time.monotonic()-start,3),
            'trace':result['trace'],'checks':{},'outputs_file':f'{profile}-{name}.json'}
    (OUT/record['outputs_file']).write_text(json.dumps(result,indent=2))
    errors=[x for x in result['trace'] if x['status']!='ok']
    record['checks']['all_tasks_succeeded']=not errors
    for kind,expect in checks.items():
        try:
            if kind=='caption_terms':
                text=result['outputs']['caption_1']['output']['answer'].lower()
                record['checks'][kind]=any(word in text for word in expect)
                record['answer']=text
            elif kind=='ocr':
                text=result['outputs']['ocr_1']['output']['text']
                record['checks'][kind]=' '.join(expect.upper().split()) in ' '.join(text.upper().split())
                record['answer']=text
            elif kind=='points':
                rows=result['outputs']['regions_1']['output']
                masks=[]
                for i,row in enumerate(rows):
                    mask=Image.open(io.BytesIO(base64.b64decode(row['mask_png_base64']))).convert('L')
                    mask.save(OUT/f'{profile}-{name}-{i}.png')
                    masks.append(mask)
                record['mask_count']=len(masks)
                record['checks']['mask_size']=all(m.size==image.size for m in masks)
                record['checks']['nonempty_masks']=bool(masks) and all(m.getbbox() for m in masks)
                record['point_hits']={label:[i for i,m in enumerate(masks) if m.getpixel(tuple(point))>=128]
                                      for label,point in expect['include'].items()}
                record['checks']['included_points']=all(record['point_hits'].values())
                record['checks']['excluded_points']=not any(m.getpixel(tuple(p))>=128 for p in expect.get('exclude',[]) for m in masks)
                if 'count' in expect:
                    record['checks']['expected_count']=len(masks)==expect['count']
                if profile=='samtok':
                    record['checks']['scores_not_fabricated']=all(r['score'] is None for r in rows)
                    record['raw_region_generations']=[r.get('raw_generation') for r in rows]
            elif kind=='spatial':
                result['outputs']['synthesis_1']['output']['answer']
                depth=result['outputs']['depth_1']['output']
                record['checks'][kind]=bool(depth['region_depths']) and depth['range'][1]>depth['range'][0]
        except (KeyError,TypeError,ValueError) as exc:
            record['checks'][kind]=False;record.setdefault('errors',[]).append(str(exc))
    uses_vlm = profile=='samtok' or any(x['task'] in ('caption','ocr','synthesis') for x in result['trace'])
    record['generation_metrics']=(requests.get(API+'/profiles',timeout=10).json()[profile].get('generation_metrics',{}) if uses_vlm else {})
    record['passed']=all(bool(v) for v in record['checks'].values())
    print(profile,name,record['passed'],record['wall_seconds'],flush=True)
    return record


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    profiles=requests.get(API+'/profiles',timeout=10).json()
    if not profiles['samtok']['available']:
        raise RuntimeError('Run scripts/setup_samtok.sh and restart the server first.')
    cats=Image.open(ROOT/'evals/fixtures/cats.png').convert('RGB')
    soccer=Image.open(ROOT/'evals/domain_images/IMG_2744.webp').convert('RGB')
    text=Image.new('RGB',(640,240),'white');ImageDraw.Draw(text).text((35,85),'OPEN NANA TEST',fill='black',font_size=52)
    cases=[
      ('caption',soccer,'Describe this image in one sentence.',{'caption_terms':['soccer','football','ball','field','pitch']}),
      ('ocr',text,'Read all visible text. Return only the transcription.',{'ocr':'OPEN NANA TEST'}),
      ('left-cat',cats,'Segment the cat on the left.',{'points':{'include':{'left_cat':(100,200)},'exclude':[(450,220)],'count':1}}),
      ('all-cats',cats,'Segment all cats.',{'points':{'include':{'left_cat':(100,200),'right_cat':(450,220)},'count':2}}),
      ('ball',soccer,'Segment the ball.',{'points':{'include':{'ball':(526,559)},'exclude':[(1240,562)]}}),
      ('marker',soccer,'Segment the white training cone on the right.',{'points':{'include':{'marker':(1240,562)},'exclude':[(526,559)]}}),
      ('spatial',soccer,'Which ball is nearest?',{'spatial':True}),
    ]
    report={'created_at':datetime.now(timezone.utc).isoformat(),'profiles':profiles,'cases':[],
            'scope':'Functional fixture checks. Point hits are not full mask IoU. Timings include first model loads; not a speed benchmark.',
            'memory_scope':'MLX peak_memory is per worker allocator, in GB; not total system RAM or total model-pool peak.'}
    for profile in sys.argv[1:] or ['samtok','compact']:
        for name,image,query,checks in cases:
            try:record=run_case(profile,name,image,query,checks)
            except Exception as exc:
                record={'profile':profile,'case':name,'passed':False,'error':str(exc)}
                print(profile,name,'ERROR',str(exc),flush=True)
            report['cases'].append(record)
            (OUT/'report.json').write_text(json.dumps(report,indent=2))
    report['summary']={p:{'passed':sum(r['passed'] for r in report['cases'] if r['profile']==p),
                           'total':sum(r['profile']==p for r in report['cases'])}
                       for p in set(r['profile'] for r in report['cases'])}
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':
    main()
