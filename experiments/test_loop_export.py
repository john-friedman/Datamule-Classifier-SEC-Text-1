"""Check the shipped model without training data, runs, or checkpoints."""
import unittest
import torch
from safetensors.torch import load_file
from models.inference import Predictor,ROOT,LOOP_NAME,preprocess,starts

class LoopExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.public=Predictor(LOOP_NAME,device='cpu')

    def test_export_is_small_and_exact(self):
        self.assertLess((ROOT/LOOP_NAME/'model.safetensors').stat().st_size,50_000_000)
        self.assertEqual(len(self.public.labels),129)
        expected=load_file(str(ROOT/LOOP_NAME/'model.safetensors'));actual=self.public.model.state_dict()
        self.assertEqual(expected.keys(),actual.keys())
        for name in expected:torch.testing.assert_close(actual[name],expected[name],rtol=0,atol=0)
        self.assertEqual([self.public.tokenizer.cls_token_id,self.public.tokenizer.sep_token_id,self.public.tokenizer.pad_token_id],[32768,32769,32770])

    def test_forced_full_depth_matches_dense_and_first_exit_skips_layers(self):
        ids=torch.randint(1,32768,(9,32),generator=torch.Generator().manual_seed(75));ids[:,0]=32768;ids[:,-1]=32769;ids[::2,-8:]=32770
        model=self.public.model;original=dict(model.config.exit_policy);original_qat=model.qat
        try:
            # Check the routing graph independently of quantizer rounding at different GEMM shapes.
            model.set_qat(False)
            with torch.inference_mode():
                dense=model(input_ids=ids,early_exit=False)
                model.config.exit_policy.update(first_margin=None,second_margin=None)
                forced=model(input_ids=ids,attention_mask=ids!=32770)
                self.assertTrue((forced.exit_layers==6).all())
                torch.testing.assert_close(forced.logits,dense.logits,rtol=1e-5,atol=1e-5)
                model.config.exit_policy.update(first_margin=0.)
                early=model(input_ids=ids)
                self.assertTrue((early.exit_layers==2).all())
                self.assertTrue(torch.isfinite(early.logits).all())
        finally:
            model.config.exit_policy=original;model.set_qat(original_qat)

    def test_preprocessing_and_long_window_sampling(self):
        text='[row 1] Cover\n# Item 1.01 Entry into a Material Definitive Agreement\n'+('The company entered a credit facility. '*1200)+'\n# SIGNATURES\nUnrelated ending'
        normalized=preprocess(text,'8-K/A',True)
        self.assertTrue(normalized.startswith('Document type: 8-K/A\n# Item 1.01'))
        self.assertNotIn('[row 1]',normalized);self.assertNotIn('SIGNATURES',normalized)
        encoded=self.public.tokenizer.encode(normalized,add_special_tokens=False,verbose=False)
        positions=starts(len(encoded),126,110,24)
        selected=[[32768]+encoded[start:start+126]+[32769] for start in positions]
        self.assertEqual(len(selected),24)
        self.assertEqual(positions[0],0)
        self.assertTrue(all(window[0]==32768 and window[-1]==32769 and len(window)<=128 for window in selected))
        self.assertEqual(starts(126,126,110,24),[0])
        self.assertEqual(starts(127,126,110,24),[0,110])
        result=self.public.predict(text,'8-K/A')
        self.assertEqual(result['windows'],24)
        self.assertEqual(len(result['predictions']),129)
        self.assertTrue(all(0<=row['probability']<=1 for row in result['predictions']))

    def test_invalid_gate_cutoff_is_rejected(self):
        for cutoff in [0,1]:
            with self.assertRaisesRegex(ValueError,'cutoff'):
                Predictor(LOOP_NAME,device='cpu',cutoff=cutoff)

if __name__=='__main__':unittest.main()
