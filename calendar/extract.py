"""Create minimal public extracts from the original release page packs; no network requests."""
from pathlib import Path
from hashlib import sha256
from gzip import GzipFile
import sys,json
from audit import pages,decode,PACK_SHA256,VIEWS
ROOT=Path(__file__).resolve().parent
def project(rows,columns):
    return [{k:r[k] for k in columns if k in r} for r in rows]
def extract(path):
    digest=sha256(path.read_bytes()).hexdigest()
    assert digest in PACK_SHA256.values(),path.name
    for view in VIEWS:
        summary,explorer=pages(path.resolve(),view)
        cfg=decode(explorer,'CONFIG')
        obj={'digest':digest,'view':view,'datasets':project(cfg['datasets'],['key','splits']),
             'methods':project(cfg['methods'],['base','variant','name']),
             'display':project(decode(summary,'POINTS'),['method','variant','rank']),
             'points':project(decode(explorer,'POINTS'),['d','m','e','s','t','it','r','i','b'])}
        file=ROOT/'downloads'/f'{digest}_{view}.json.gz'
        encoded=json.dumps(obj,separators=(',',':')).encode()
        with file.open('wb') as f,GzipFile(fileobj=f,mode='wb',filename='',mtime=0) as z:z.write(encoded)
        print(file.name,len(obj['points']))
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    if len(sys.argv)<2:raise SystemExit('Provide paths to original SQLite release packs listed in packs.tsv.')
    for p in sys.argv[1:]:extract(Path(p))
