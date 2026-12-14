#!/usr/bin/env python3
"""Pinned RedPajama-v2 English sample; exact-document split before tokenization."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPO='togethercomputer/RedPajama-Data-V2'
REVISION='aa033f6b6480c445557e9118283993403f069f6a'
FILES=['sample/documents/2023-06/0000/en_head.json.gz','sample/documents/2023-06/0000/en_middle.json.gz']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def prepare(out,allow_download=False):
    from huggingface_hub import hf_hub_download
    import sentencepiece as spm
    out=Path(out)
    if (out/'COMPLETE').exists():
        m=json.loads((out/'manifest.json').read_text())
        for file,sha in m['artifacts_sha256'].items():
            if digest(out/file)!=sha:raise ValueError('Prepared corpus changed: '+file)
        print('Verified existing corpus:',out);return
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty data directory; incomplete preparation is not silently reused')
    out.mkdir(parents=True,exist_ok=True)
    docs={k:[] for k in ['train','val','test']};seen=set();source_hashes={};duplicates=0
    for name in FILES:
        path=hf_hub_download(REPO,name,repo_type='dataset',revision=REVISION,
                             cache_dir=ROOT/'.cache/huggingface/hub',local_files_only=not allow_download)
        source_hashes[name]=digest(path)
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                row=json.loads(line);text=' '.join(row['raw_content'].split())
                if len(text)<128:continue
                sha=hashlib.sha256(text.encode()).hexdigest()
                if sha in seen:duplicates+=1;continue
                seen.add(sha);bucket=int(sha[:8],16)%100
                split='val' if bucket<2 else 'test' if bucket<4 else 'train'
                docs[split].append((sha,text))
    # Hash order mixes both source shards before applying token caps.
    for split in docs:docs[split].sort(key=lambda pair:pair[0])
    # Fit vocabulary using training documents only; validation/test never fit it.
    with tempfile.TemporaryDirectory(dir=out) as temp:
        fit=Path(temp)/'fit.txt';chars=0
        with fit.open('w') as f:
            for _,text in docs['train']:
                for start in range(0,len(text),3000):f.write(text[start:start+3000]+'\n')
                chars+=len(text)
                if chars>=16_000_000:break
        spm.SentencePieceTrainer.train(input=str(fit),model_prefix=str(out/'tokenizer'),vocab_size=8192,
            model_type='bpe',character_coverage=.9995,byte_fallback=True,shuffle_input_sentence=False,
            input_sentence_size=0,num_threads=1,bos_id=-1,eos_id=1,unk_id=0,pad_id=-1,
            hard_vocab_limit=False,minloglevel=2)
    tokenizer=spm.SentencePieceProcessor(model_file=str(out/'tokenizer.model'))
    limits={'train':8_000_000,'val':100_000,'test':100_000};counts={};ids={}
    for split in docs:
        chunks=[];total=0;ids[split]=[]
        for sha,text in docs[split]:
            seq=tokenizer.encode(text,out_type=int)+[tokenizer.eos_id()]
            seq=seq[:limits[split]-total]
            chunks.append(np.asarray(seq,dtype=np.uint16));total+=len(seq);ids[split].append(sha)
            if total>=limits[split]:break
        if not chunks:raise ValueError('Empty '+split)
        np.concatenate(chunks).tofile(out/(split+'.bin'));counts[split]=total
    assert not set(ids['train'])&set(ids['val']) and not set(ids['train'])&set(ids['test']) and not set(ids['val'])&set(ids['test'])
    (out/'document_hashes.json').write_text(json.dumps(ids))
    metadata=dict(dataset=REPO,revision=REVISION,source_files_sha256=source_hashes,token_counts=counts,
                  vocab_size=tokenizer.vocab_size(),tokenizer='SentencePiece BPE trained on training documents only',
                  sentencepiece_version=spm.__version__,exact_duplicates_removed=duplicates,
                  split_rule='SHA256(normalized full text) mod 100: val 0-1, test 2-3, train 4-99',
                  available_documents={k:len(v) for k,v in docs.items()},used_documents={k:len(v) for k,v in ids.items()},
                  dtype='uint16',official_paper_replication=False,
                  document_order='Full-document SHA256 ascending, then token cap; deterministic mixing across source files',
                  limitations='English public sample with token cap; exact duplicates removed, near duplicates not assessed; tokenizer/model/budget differ from original paper.')
    metadata['artifacts_sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2));(out/'COMPLETE').write_text('Prepared and split by document\n')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'data/language_rpv2_8k'));p.add_argument('--allow-download',action='store_true')
    a=p.parse_args();prepare(a.out,a.allow_download)
