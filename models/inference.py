"""Offline inference for 129-label BERT, ALBERT, PABEE and SEC Loop models."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('DISABLE_KERNEL_MAPPING', '1')
os.environ.setdefault('USE_HUB_KERNELS', 'NO')

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re

import numpy as np
import torch
from safetensors.torch import load as load_safetensors
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast


ROOT = Path(__file__).resolve().parent
LOOP_NAME = 'electra-loop-early-exit-sec-pretrain'
MODEL_NAMES = ['tiny', 'mini', 'small', 'albert', 'pabee', LOOP_NAME]


def load_model(directory):
    directory = Path(directory)
    # Parts are consecutive byte ranges of the original safetensors file.
    parts = sorted(directory.glob('model.safetensors.part-*-of-*'))
    if not parts and not (directory/'model.safetensors').is_file():
        raise FileNotFoundError(f'No model weights found in {directory}')
    match = re.fullmatch(r'model\.safetensors\.part-\d{5}-of-(\d{5})', parts[0].name) if parts else None
    count = int(match[1]) if match else 0
    expected = [directory/f'model.safetensors.part-{i:05d}-of-{count:05d}'
                for i in range(1, count+1)]
    if parts and (not count or parts != expected):
        raise ValueError(f'Incomplete or inconsistent model weight parts in {directory}')
    raw_config = json.loads((directory/'config.json').read_text(encoding='utf-8'))
    loop = raw_config.get('model_type') == 'electra_loop_early_exit'
    if loop:
        if __package__:
            from .electra_loop import ElectraLoopForSequenceClassification
        else:
            from electra_loop import ElectraLoopForSequenceClassification
        model = ElectraLoopForSequenceClassification(raw_config)
    else:
        config = AutoConfig.from_pretrained(directory, local_files_only=True)
        pabee = 'AlbertPabeeForSequenceClassification' in (config.architectures or [])
        if (directory/'model.safetensors').is_file() and not pabee:
            return AutoModelForSequenceClassification.from_pretrained(
                directory, local_files_only=True, attn_implementation='sdpa', dtype=torch.float32)
        if pabee:
            if __package__:
                from .albert_pabee import AlbertPabeeForSequenceClassification
            else:
                from albert_pabee import AlbertPabeeForSequenceClassification
            model = AlbertPabeeForSequenceClassification(config)
        else:
            model = AutoModelForSequenceClassification.from_config(
                config, attn_implementation='sdpa', dtype=torch.float32)
    state_dict = load_safetensors(b''.join(part.read_bytes() for part in parts) if parts else (directory/'model.safetensors').read_bytes())
    model.load_state_dict(state_dict, strict=True)
    return model


def preprocess(text, document_type='8-K', albert=False):
    text = re.sub(r'\[row \d+\]\s*', '', text)
    if document_type == '8-K' or (albert and document_type == '8-K/A'):
        item = re.search(r'(?im)^(?:#{1,6}\s*)?item\s*[1-9]\.\d{2}\b' if albert else r'(?im)^item\s*[1-9]\.\d{2}\b', text)
        if item:
            text = text[item.start():]
        signature = re.search(r'(?im)^(?:#{1,6}\s*)?signatures?\s*$' if albert else r'(?im)^signatures?\s*$', text)
        if signature:
            text = text[:signature.start()]
    return 'Document type: '+document_type+'\n'+text.strip()


def starts(length, content=510, stride=446, max_windows=6):
    values = list(range(0, max(1, length), stride))
    if len(values) > 1 and values[-2]+content >= length:
        values.pop()
    if len(values) > max_windows:
        values = [values[i] for i in np.rint(np.linspace(0, len(values)-1, max_windows)).astype(int)]
    return values


class Predictor:
    def __init__(self, model='small', device='auto', cutoff=.5, patience=4):
        if model not in MODEL_NAMES:
            raise ValueError('model must be one of: '+', '.join(MODEL_NAMES))
        if not 0 <= cutoff <= 1:
            raise ValueError('cutoff must be between 0 and 1')
        if model == 'pabee' and (patience < 0 or not 0 < cutoff < 1):
            raise ValueError('PABEE requires nonnegative patience and cutoff strictly between 0 and 1')
        if model == LOOP_NAME and not 0 < cutoff < 1:
            raise ValueError('Loop early exit requires cutoff strictly between 0 and 1')
        torch.set_num_threads(4)
        self.name = model; self.cutoff = float(cutoff); self.patience = patience
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        self.use_bf16 = False
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                self.use_bf16 = torch.cuda.is_bf16_supported()
        directory = ROOT/model
        if model == LOOP_NAME:
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True,
                use_fast=model not in ['albert','pabee'])
        self.model = load_model(directory).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if len(self.labels) != 129:
            raise ValueError('Expected a full 129-label Senpai classifier')

    @torch.inference_mode()
    def predict(self, text, document_type='8-K'):
        loop = self.name == LOOP_NAME
        ids = self.tokenizer.encode(preprocess(text, document_type, self.name in ['albert','pabee',LOOP_NAME]), add_special_tokens=False, verbose=False)
        ids = ids or [self.tokenizer.unk_token_id]
        content = self.model.config.window_content_tokens if loop else 510
        offsets = starts(len(ids), content, self.model.config.window_stride, self.model.config.max_windows) if loop else starts(len(ids))
        windows = sorted([ids[start:start+content] for start in offsets], key=len)
        length = ((max(map(len, windows))+2+7)//8)*8
        input_ids = torch.full((len(windows), length), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, window in enumerate(windows):
            values = [self.tokenizer.cls_token_id]+window+[self.tokenizer.sep_token_id]
            input_ids[i,:len(values)] = torch.tensor(values)
            attention_mask[i,:len(values)] = 1
        compute = torch.autocast('cuda', dtype=torch.bfloat16) if self.use_bf16 else nullcontext()
        with compute:
            options = dict(patience=self.patience, cutoff=self.cutoff) if self.name == 'pabee' else {}
            if loop:
                options = dict(cutoff=self.cutoff)
            probabilities = self.model(input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device), **options).logits.float().amax(0).sigmoid().cpu().numpy()
        predictions = [dict(label=label, probability=float(probabilities[i]),
                            detected=bool(probabilities[i] >= self.cutoff)) for i,label in enumerate(self.labels)]
        predictions.sort(key=lambda row:-row['probability'])
        return dict(model=self.name, cutoff=self.cutoff, windows=len(windows), predictions=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_NAMES, default='small')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text')
    source.add_argument('--text-file', type=Path)
    parser.add_argument('--document-type', default='8-K')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N')
    parser.add_argument('--cutoff', type=float, default=.5)
    parser.add_argument('--patience', type=int, default=4, help='PABEE stable transitions before exit; 0 runs all layers')
    args = parser.parse_args()
    text = args.text_file.read_text(encoding='utf-8') if args.text_file else args.text
    predictor = Predictor(args.model, args.device, args.cutoff, args.patience)
    print(json.dumps(predictor.predict(text, args.document_type), indent=2))


if __name__ == '__main__':
    main()
