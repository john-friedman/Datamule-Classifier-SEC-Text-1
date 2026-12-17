"""Offline SEC-pretrained Loop classifier with actual active-window early exits."""
import math
import torch
from torch import nn
import torch.nn.functional as F

VOCAB, CLS, SEP, PAD, MASK = 32772, 32768, 32769, 32770, 32771

class Linear(nn.Linear):
    qat = False
    def forward(self, x):
        if not self.qat: return F.linear(x, self.weight, self.bias)
        # Per-output weight scales, dynamic per-token activation scales.
        w = self.weight
        ws = w.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
        xs = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
        qw = (w / ws).round().clamp(-127, 127) * ws
        qx = (x / xs).round().clamp(-127, 127) * xs
        return F.linear(x + (qx-x).detach(), w + (qw-w).detach(), self.bias)

class Block(nn.Module):
    compact_residual = False
    def __init__(self, h, heads):
        super().__init__(); self.h, self.heads = h, heads
        self.qkv = Linear(h, 3*h); self.out = Linear(h, h)
        self.ff1 = Linear(h, 4*h); self.ff2 = Linear(4*h, h)
        self.n1 = nn.LayerNorm(h, eps=1e-12); self.n2 = nn.LayerNorm(h, eps=1e-12)
    def forward(self, x, mask=None):
        b, s, h = x.shape
        q, k, v = self.qkv(x).view(b, s, 3, self.heads, h//self.heads).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), attn_mask=mask)
        x = self.n1(x + self.out(a.transpose(1,2).reshape(b, s, h)))
        if self.compact_residual: x = x.to(q.dtype)
        y = self.n2(x + self.ff2(F.gelu(self.ff1(x), approximate='tanh')))
        return y.to(q.dtype) if self.compact_residual else y

class Encoder(nn.Module):
    def __init__(self, embedding, h, depth, heads, unique=None):
        super().__init__(); self.embedding = embedding; self.depth = depth
        self.positions = nn.Embedding(512, 128); self.norm = nn.LayerNorm(128, eps=1e-12)
        self.proj = Linear(128, h)
        self.blocks = nn.ModuleList([Block(h, heads) for _ in range(unique or depth)])
    def states(self, ids, mask=None):
        x = self.proj(self.norm(self.embedding(ids) + self.positions.weight[:ids.shape[1]]))
        for i in range(self.depth):
            block = self.blocks[i % len(self.blocks)]
            if not self.training and getattr(block, '_compiled_call_impl', None) is not None:
                x = block.forward(x, mask)
            else:
                if self.training and getattr(block, '_compiled_call_impl', None) is not None:
                    # Compile one kernel family per padded width; only batch size varies.
                    torch._dynamo.mark_static(x,1)
                    if mask is not None: torch._dynamo.mark_static(mask,3)
                x = block(x, mask)
            if len(self.blocks) == self.depth or (i+1) % len(self.blocks) == 0: yield x
    def forward(self, ids, mask=None):
        for x in self.states(ids, mask): pass
        return x


class LoopClassifier(nn.Module):
    def __init__(self,classes=129,qat=True):
        super().__init__();self.encoder=Encoder(nn.Embedding(VOCAB,128),256,6,4,unique=2)
        self.heads=nn.ModuleList([nn.Sequential(nn.Dropout(.1),nn.Linear(256,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,classes)) for _ in range(3)])
        self.classes=classes;self.set_qat(qat)
        for block in self.encoder.blocks:block.compact_residual=True
    def set_qat(self,value):
        self.qat=bool(value)
        for module in self.encoder.modules():
            if isinstance(module,Linear):module.qat=bool(value)
    def forward(self,ids,windows_per_document=1,targets=None,all_windows=False,distill=.1):
        mask=(ids!=PAD)[:,None,None,:]
        values=torch.stack([self.heads[i](x[:,0]) for i,x in enumerate(self.encoder.states(ids,mask))],1)
        document=values.view(-1,windows_per_document,3,self.classes).amax(1)
        loss=None
        if targets is not None:
            losses=F.binary_cross_entropy_with_logits(document.float(),targets[:,None,:].float().expand_as(document),reduction='none').mean((0,2))
            loss=(losses*losses.new_tensor([.2,.3,.5])).sum()
            if distill:
                teacher=values[:,-1].detach().float().sigmoid()
                kd=F.binary_cross_entropy_with_logits(values[:,:2].float(),teacher[:,None,:].expand(-1,2,-1))
                loss=loss+distill*kd
        return dict(loss=loss,logits=document[:,-1],layer_logits=document,window_logits=values if all_windows else None)
    @staticmethod
    def sliced(module,x,start,end):
        w=module.weight[start:end];b=module.bias[start:end]
        if module.qat:
            ws=w.detach().abs().amax(-1,keepdim=True).clamp_min(1e-8)/127
            xs=x.detach().abs().amax(-1,keepdim=True).clamp_min(1e-8)/127
            w=w+((w/ws).round().clamp(-127,127)*ws-w).detach()
            x=x+((x/xs).round().clamp(-127,127)*xs-x).detach()
        return F.linear(x,w,b)
    @staticmethod
    def pointwise(block,x,context,dtype):
        x=block.n1(x+block.out(context))
        if block.compact_residual:x=x.to(dtype)
        y=block.n2(x+block.ff2(F.gelu(block.ff1(x),approximate='tanh')))
        return y.to(dtype) if block.compact_residual else y
    @torch.inference_mode()
    def early(self,ids,cutoff=.5,first_margin=None,second_margin=0.,agreement=True):
        if self.training:raise ValueError('Call eval() before early inference')
        enc=self.encoder;mask=(ids!=PAD)[:,None,None,:];active=torch.arange(len(ids),device=ids.device)
        x=enc.proj(enc.norm(enc.embedding(ids)+enc.positions.weight[:ids.shape[1]]))
        selected=torch.empty((len(ids),self.classes),device=ids.device,dtype=torch.float32)
        depths=torch.empty(len(ids),device=ids.device,dtype=torch.int32);previous=None
        boundary=math.log(cutoff/(1-cutoff));block=enc.blocks[1]
        for stage in range(3):
            x=enc.blocks[0](x,mask);batch,seq,_=x.shape
            kv=self.sliced(block.qkv,x,256,768).view(batch,seq,2,4,64)
            query=self.sliced(block.qkv,x[:,:1],0,256).view(batch,1,4,64).transpose(1,2)
            key,value=kv.unbind(2)
            context=F.scaled_dot_product_attention(query,key.transpose(1,2),value.transpose(1,2),attn_mask=mask)
            cls=self.pointwise(block,x[:,:1],context.transpose(1,2).reshape(batch,1,256),query.dtype)
            logits=self.heads[stage](cls[:,0]).float();pred=logits>=boundary
            margin=first_margin if stage==0 else second_margin
            done=torch.zeros(batch,device=ids.device,dtype=torch.bool) if margin is None else (logits-boundary).abs().amin(1)>=margin
            if stage==1 and agreement:done=done&(pred==previous).all(1)
            if stage==2:done=torch.ones_like(done)
            indices=torch.nonzero(done,as_tuple=False).flatten()
            selected.index_copy_(0,active[indices],logits[indices]);depths.index_fill_(0,active[indices],2*(stage+1))
            keep=torch.nonzero(~done,as_tuple=False).flatten()
            if not len(keep):break
            x=x.index_select(0,keep);mask=mask.index_select(0,keep);active=active.index_select(0,keep);previous=pred.index_select(0,keep)
            key=key.index_select(0,keep);value=value.index_select(0,keep)
            query=self.sliced(block.qkv,x,0,256).view(len(keep),seq,4,64).transpose(1,2)
            context=F.scaled_dot_product_attention(query,key.transpose(1,2),value.transpose(1,2),attn_mask=mask)
            x=self.pointwise(block,x,context.transpose(1,2).reshape(len(keep),seq,256),query.dtype)
        return selected,depths


from types import SimpleNamespace


class ElectraLoopForSequenceClassification(LoopClassifier):
    """Six executed layers, two shared blocks, and three multilabel exit heads."""
    def __init__(self, config):
        config = dict(config)
        expected = (32772, 128, 256, 6, 2, 4, 129)
        actual = tuple(config[key] for key in ['vocab_size', 'embedding_size', 'hidden_size',
            'num_hidden_layers', 'num_unique_blocks', 'num_attention_heads', 'num_labels'])
        if actual != expected:
            raise ValueError('Unsupported SEC Loop architecture: '+str(actual))
        super().__init__(classes=config['num_labels'], qat=config.get('qat', True))
        config['id2label'] = {int(i): label for i, label in config['id2label'].items()}
        self.config = SimpleNamespace(**config)

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                cutoff=None, early_exit=True):
        if self.training:
            raise ValueError('Call eval() before inference')
        if attention_mask is not None:
            input_ids = input_ids.masked_fill(~attention_mask.bool(), PAD)
        cutoff = self.config.cutoff if cutoff is None else cutoff
        if not 0 < cutoff < 1:
            raise ValueError('Loop early exit requires cutoff strictly between zero and one')
        if early_exit:
            gates = self.config.exit_policy
            logits, depths = self.early(input_ids, cutoff=cutoff,
                first_margin=gates['first_margin'], second_margin=gates['second_margin'],
                agreement=gates['agreement'])
        else:
            logits = LoopClassifier.forward(self, input_ids, all_windows=True)['window_logits'][:, -1].float()
            depths = torch.full((len(input_ids),), 6, device=input_ids.device, dtype=torch.int32)
        return SimpleNamespace(logits=logits, exit_layers=depths)
