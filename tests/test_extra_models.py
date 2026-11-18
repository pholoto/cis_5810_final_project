"""Verify expanded detector order, family votes, training guards, and source recipes."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from ai_detector.config import CACHE
from ai_detector.additional_models import training_blocker
from ai_detector.additional_training import recipe, learning_rate
from ai_detector.ensemble import MetaClassifier, votes, fit_meta, predict_meta, DEFAULT_CONFIG
from ai_detector.reconstructions import training_rows
from ai_detector.manifests import manifest_digest


class AdditionalModelTests(unittest.TestCase):
    def test_all_trainable_detectors_default_to_twenty_epochs(self):
        from ai_detector.config import ALL_MODELS
        from ai_detector.training_recipes import recipe as all_recipes
        for name in ALL_MODELS:
            if name == 'npr_no_crop':
                continue
            with self.subTest(model=name):
                self.assertEqual(all_recipes(name)['epochs'], 20)
                self.assertEqual(all_recipes(name, epochs=3)['epochs'], 3)

    def test_spai_uses_published_unscaled_learning_rates(self):
        config=recipe('spai')
        self.assertEqual((config['lr'],config['warmup_lr'],config['min_lr']),(.0005,2.5e-7,2.5e-7))
        parameters=[torch.nn.Parameter(torch.ones(1)),torch.nn.Parameter(torch.ones(1))]
        opt=torch.optim.AdamW([{'params':[parameters[0]],'lr_scale':1.},
                               {'params':[parameters[1]],'lr_scale':.2}],lr=config['lr'])
        learning_rate(opt,config,0,0,2000)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],2.5e-7)
        learning_rate(opt,config,2,250,2000)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],(.0005+2.5e-7)/2)
        self.assertAlmostEqual(opt.param_groups[1]['lr'],(.0001+2.5e-7)/2)
        learning_rate(opt,config,20,2000,2000)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],2.5e-7)

    def test_fatformer_freezes_shared_backbone_but_updates_adapters(self):
        from ai_detector.additional_training import trainable_model
        model=torch.nn.Module()
        model.clip_model=torch.nn.Module()
        model.clip_model.backbone=torch.nn.Linear(3,3)
        model.clip_model.forgery_aware_adapter=torch.nn.Linear(3,3)
        model.image_encoder=model.clip_model.backbone
        model.language_guided_alignment=torch.nn.Linear(3,2)
        trainable_model(model,'fatformer')
        self.assertTrue(all(not p.requires_grad for p in model.image_encoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.clip_model.forgery_aware_adapter.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.language_guided_alignment.parameters()))
        config=recipe('fatformer')
        opt=torch.optim.Adam(model.language_guided_alignment.parameters(),lr=config['lr'])
        for epoch,expected in [(0,.0004),(9,.0004),(10,.00036),(20,.000324)]:
            learning_rate(opt,config,epoch,0,100)
            self.assertAlmostEqual(opt.param_groups[0]['lr'],expected)

    def test_dynamic_features_and_one_vote_per_family(self):
        order=['community_forensics','npr','npr_progan','effort_genimage','effort_chameleon','spai','drct_clip_sdv14','drct_convnext_sdv14','fatformer']
        scores=np.array([[1,1,1,0,0,1,0,0,0]],dtype=float)
        result=votes(scores,order)
        self.assertAlmostEqual(result['majority_vote_9'][0],4/9)
        self.assertAlmostEqual(result['family_vote_6'][0],3/6)
        rng=np.random.default_rng(3)
        x=rng.uniform(.1,.9,(20,len(order)));y=np.arange(20)%2
        model,mean,scale,_=fit_meta(x,y,dict(DEFAULT_CONFIG,epochs=1))
        self.assertEqual(model.layers[0].in_features,len(order))
        self.assertTrue(np.isfinite(predict_meta(model,mean,scale,x)).all())
        with self.assertRaisesRegex(ValueError,'columns'):
            votes(scores,order[:-1])

    def test_training_limits_and_model_specific_schedules(self):
        self.assertIsNone(training_blocker('fatformer'))
        fat=recipe('fatformer')
        self.assertEqual((fat['epochs'],fat['effective_batch'],fat['lr']), (20,256,.0004))
        self.assertIn('reconstructed',training_blocker('drct_convnext_sdv14'))
        self.assertIsNone(training_blocker('drct_convnext_sdv14',Path('manifest')))
        npr=recipe('npr')
        self.assertEqual((npr['optimizer'],npr['lr'],npr['epochs']),('adam',.0002,20))
        opt=torch.optim.Adam([torch.nn.Parameter(torch.ones(1))],lr=npr['lr'])
        learning_rate(opt,npr,10,10,500)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],.0002)
        learning_rate(opt,npr,11,11,500)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],.00018)
        self.assertEqual(recipe('spai')['optimizer'],'native_spai')
        self.assertEqual(recipe('drct_clip_sdv14')['effective_batch'],256)
        self.assertEqual(recipe('drct_convnext_sdv14')['effective_batch'],64)

    def test_reconstruction_manifest_cannot_include_stacking_images(self):
        CACHE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            root=Path(directory); image=root/'rec.png';image.write_bytes(b'fixture')
            row=dict(sha256='source',path='original.png',label=0,split='train',training_role='detector')
            manifest=root/'manifest.jsonl'
            record=dict(sha256='source',reconstruction_path=str(image.resolve()),
                        reconstruction_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            manifest.write_text(json.dumps(record)+'\n')
            manifest.with_suffix('.protocol.json').write_text(json.dumps(dict(
                upstream_recipe='DRCT-50step-empty-prompt-guidance7.5-seed2023',
                manifest_sha256=manifest_digest(manifest))))
            combined=training_rows([row],manifest)
            self.assertEqual([r['label'] for r in combined],[0,1])
            with self.assertRaisesRegex(ValueError,'exactly'):
                training_rows([dict(row,sha256='stacking')],manifest)
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                training_rows([row],manifest)

    def test_drct_checkpointed_features_preserve_loss_and_gradients(self):
        import copy
        from ai_detector.additional_training import loss_for
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.GELU())
                self.fc=torch.nn.Linear(5,2)
            def forward(self,x,return_feature=False):
                features=self.model(x)
                logits=self.fc(features)
                return (logits,features) if return_feature else logits
        torch.manual_seed(4)
        original=Model();chunked=copy.deepcopy(original)
        x=torch.randn(8,3);y=torch.tensor([0,1,0,1,1,0,1,1])
        a=loss_for(original,x,y,'drct_convnext_sdv14',{})
        b=loss_for(chunked,x,y,'drct_convnext_sdv14',{'feature_chunk_size':3})
        a.backward();b.backward()
        torch.testing.assert_close(a,b)
        for left,right in zip(original.parameters(),chunked.parameters()):
            torch.testing.assert_close(left.grad,right.grad)
