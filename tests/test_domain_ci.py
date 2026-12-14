import json
import unittest
from unittest.mock import Mock
from PIL import Image
from backend.grounding import localize, scoped_text_target
from backend.planning import plan_query, validate_plan
from evals.domain_audit import CASES, ROOT, audit


class UploadedExamples(unittest.TestCase):
    def test_all_uploaded_examples(self):
        self.assertEqual({(ROOT/c['image']).resolve() for c in CASES},
                         {p.resolve() for p in (ROOT/'evals/domain_images').iterdir()
                          if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}})
        self.assertEqual(len(CASES),len({c['id'] for c in CASES}))
        for case in CASES:
            with self.subTest(case=case['id']):
                with Image.open(ROOT/case['image']) as im:
                    im.verify()
                plan=plan_query(case['query'])
                validate_plan(plan)
                self.assertEqual([n.task for n in plan],case['tasks'])

    def test_compound_prompts(self):
        cases={c['id']:c for c in CASES}
        for name,proposed,expected in [('soccer-training',['player','ball'],['player','ball']),
                                       ('car-scratch',['car'],['scratches','scuffs']),
                                       ('korean-street-food',['tteokbokki','sundae'],['rice cakes','blood sausage']),
                                       ('yeonhui-storefront',['Cafe ABC','7'],['storefront sign','storefront']),
                                       ('jewelry-display',['ring','Ring','earring'],['ring','earring'])]:
            ask=Mock(return_value=json.dumps(dict(intent='locate',targets=proposed,tools=['segment'],color='')))
            rows=localize(None,cases[name]['query'],{},ask,lambda im,q,u:[u['concept']])
            self.assertEqual(rows,expected)
        self.assertIsNone(scoped_text_target(cases['subway-cable-lines']['query'],'main bundles'))
        self.assertEqual(scoped_text_target('Read the label on the nearest bottle','bottle'),'bottle')

    def test_empty_outputs_fail_even_when_calls_succeed(self):
        case=dict(tasks=['regions','ocr','caption'],checks_pending=[])
        steps=[dict(task=t,status='ok',output='') for t in ('ocr','answer')]
        steps.append(dict(task='segment ball',status='ok',output=[],accepted=False))
        self.assertEqual(len(audit(case,steps)['errors']),3)
        steps.extend([dict(task='ocr contrast',status='ok',output='ABC'),
                      dict(task='answer',status='ok',output='Text reads ABC.'),
                      dict(task='segment ball',status='ok',output=[{}],accepted=True)])
        self.assertEqual(audit(case,steps)['errors'],[])
        self.assertEqual(audit(case,steps)['review'],[])

    def test_retry_identity_and_balanced_answer(self):
        from unittest.mock import patch
        from backend import compare
        from backend.runtime import _png_data
        mask = _png_data(Image.new('L',(8,8),255))
        raw=json.dumps(dict(intent='locate',targets=['ring','pendant'],tools=['segment'],color=''))
        def segment(im,q,u):
            name=u['concept']
            if name=='pendant' and u['threshold']>.3:
                return []
            return [dict(label=name,box=[0,0,8,8],mask_png_base64=mask,score=.8)]*(40 if name=='ring' else 1)
        with patch.dict('os.environ',{'ROUTER_GGUF':''}), patch.object(
                compare,'_qwen_answer',side_effect=[raw,'answer']) as ask, patch.object(
                compare,'_call_regions',side_effect=segment) as sam:
            compare.compare(Image.new('RGB',(8,8)),'Locate the ring and pendant')
        self.assertEqual([call.args[2]['concept'] for call in sam.call_args_list],['ring','pendant','pendant'])
        prompt=ask.call_args.args[1]
        evidence=json.JSONDecoder().raw_decode(prompt[prompt.index('{"unconfirmed_targets"'):])[0]
        self.assertEqual([r[0] for r in evidence['boxes'][:2]],['ring','pendant'])

    def test_spots_require_correct_class_and_location(self):
        from backend.runtime import _png_data
        from evals.domain_audit import spot_checks, normalize, PROBES
        self.assertEqual(set(PROBES),{case['id'] for case in CASES})
        mask=Image.new('L',(320,240))
        mask.putpixel((109,116),255)
        row=dict(label='soccer ball',mask_png_base64=_png_data(mask),score=.9)
        result=spot_checks(PROBES['soccer-training'],[dict(task='segment ball',accepted=True,output=[row])])
        self.assertEqual(result,{'player':False,'ball in play':True})
        self.assertEqual(normalize('KAVÁRNA PRAHA'),normalize('Kavarna Praha'))

    def test_ocr_loop_does_not_erase_repeated_real_labels(self):
        from backend.compare import ocr_evidence
        labels='PASS\nPASS'
        self.assertEqual(ocr_evidence(labels),dict(ocr=labels))
        noisy='SOS\n'+('안전조심\n'*8)+'안전'
        self.assertEqual(ocr_evidence(noisy)['ocr'],'SOS')
        self.assertIn('ocr_warning',ocr_evidence(noisy))

    def test_invalid_route_recovers_with_two_names(self):
        answers=Mock(side_effect=['invalid','shirt, sleeve'])
        result=localize(None,'Locate shirt and sleeve',{},answers,lambda im,q,u:[u['concept']])
        self.assertEqual(result,['shirt','sleeve'])

    def test_dessert_keeps_its_name(self):
        from backend.router import constrain
        self.assertEqual(constrain('Locate the sundae and cake',dict(tools=['segment'],
                         targets=['sundae','cake']))['targets'],['sundae','cake'])

    def test_zoom_returns_to_original_grid(self):
        from backend.grounding import proposal_crop,remap
        from backend.runtime import _png_data
        from backend.vision_tools import decode
        size=(360,640)
        crop=proposal_crop(size,[{'box':[55,225,155,245]}])
        self.assertEqual(crop,(37,207,173,263))
        tile=Image.new('L',(136,56))
        tile.paste(255,(18,18,118,38))
        row=remap([{'mask_png_base64':_png_data(tile)}],size,crop)[0]
        self.assertEqual(row['box'],[55,225,155,245])
        self.assertEqual(decode(row['mask_png_base64']).size,size)

    def test_disambiguate_tall_column_only_when_supported(self):
        from unittest.mock import patch
        from backend import compare
        from backend.runtime import _png_data
        image=Image.new('RGB',(100,100))
        raw=json.dumps(dict(intent='locate',targets=['column'],tools=['segment'],color=''))
        def segment(im,q,u):
            mask=_png_data(Image.new('L',im.size,255))
            return [dict(label=u['concept'],box=box,mask_png_base64=mask,score=.4)
                    for box in [[0,85,5,95],[92,1,98,66]]]
        with patch.dict('os.environ',{'ROUTER_GGUF':''}), patch.object(
                compare,'_qwen_answer',side_effect=[raw,'answer']) as ask, patch.object(
                compare,'_call_regions',side_effect=segment) as sam:
            compare.compare(image,'Locate the column')
        self.assertEqual([call.args[2]['concept'] for call in sam.call_args_list],['column','tall column'])
