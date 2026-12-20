"""Export public receipts only, then read back and verify all archived signer sets."""
import argparse
import base64
import gzip
import json
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

def verify_export(ledgers):
    for ledger in ledgers:
        keys=[Ed25519PublicKey.from_public_bytes(base64.b64decode(k)) for k in ledger['public_keys']]
        previous=ledger['genesis']
        for it,certificate in enumerate(ledger['certificates']):
            proposal=certificate['proposal']
            block=proposal['block']
            assert block['Data']['Iteration']==it and base64.b64decode(block['PrevBlockHash']).hex()==previous
            previous=base64.b64decode(block['Hash']).hex()
            votes=certificate['votes']
            assert sorted(v['node'] for v in votes)==list(range(8)) and proposal['proposer']['node']==0
            for kind,rows in [('proposal',[proposal['proposer']]),('vote',votes)]:
                message=json.dumps(['cobra-stage8-v1',ledger['network'],kind,it,previous],separators=(',',':')).encode()
                for row in rows:
                    keys[row['node']].verify(base64.b64decode(row['signature']), message)
        assert len(ledger['certificates'])==ledger['restart_height']
        assert previous==ledger['restart_head']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('live','control','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    ledgers=[]
    for rule,location in [('stage8',args.live),('stats_top2',args.control)]:
        for root in sorted(location.glob('chain-*')):
            config=json.loads((root/'node-0.json').read_text())
            state=json.loads((root/'state-0.json').read_text())
            restart=json.loads((root/'restart.json').read_text())
            ledgers.append(dict(rule=rule,chain=root.name,network=state['network'],genesis=state['genesis'],
                                public_keys=[m['key'] for m in config['members']],certificates=state['committed'],
                                restart_height=restart['height'],restart_head=restart['head']['block']))
    with args.out.open('xb') as f:
        f.write(gzip.compress(json.dumps(ledgers,separators=(',',':')).encode(),mtime=0))
    verify_export(json.loads(gzip.decompress(args.out.read_bytes())))
