"""Persistent run registry: scientific identity, reuse, failure retention and leases."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3

def digest_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def scientific_identity(config,job,data,source,hardware):
    # Lists of other jobs and reporting/storage metadata do not alter this run.
    ignored={'purpose','methods','seeds','learning_rates','loss_thresholds','target_patience','checkpoint_every'}
    cfg={k:v for k,v in config.items() if k not in ignored}
    method={k:v for k,v in job['method'].items() if k!='name'}
    payload=dict(config=cfg,optimizer=method,seed=job['seed'],lr=job['lr'],
                 data=data,source=source,hardware=hardware)
    encoded=json.dumps(payload,sort_keys=True,separators=(',',':'))
    return hashlib.sha256(encoded.encode()).hexdigest(),payload

class Registry:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=30)
        self.db.row_factory=sqlite3.Row
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS runs (key TEXT PRIMARY KEY, path TEXT NOT NULL, status TEXT NOT NULL,
          identity_json TEXT NOT NULL, owner_pid INTEGER, artifacts_json TEXT NOT NULL DEFAULT '{}',
          updated_utc TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL,
          time_utc TEXT NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS usages (key TEXT NOT NULL, purpose TEXT NOT NULL, PRIMARY KEY(key,purpose));
        CREATE TABLE IF NOT EXISTS measurements (signature TEXT PRIMARY KEY, result_json TEXT NOT NULL, origin TEXT NOT NULL);
        ''');self.db.commit()

    @staticmethod
    def now():return datetime.now(timezone.utc).isoformat()

    def event(self,key,event,detail=''):
        self.db.execute('INSERT INTO events(key,time_utc,event,detail) VALUES(?,?,?,?)',(key,self.now(),event,str(detail)))

    def lookup(self,key):
        r=self.db.execute('SELECT * FROM runs WHERE key=?',(key,)).fetchone()
        if r is None:return None
        d=dict(r);path=Path(d['path'])
        if not path.exists() and d['status']!='reserved':
            raise FileNotFoundError('Registered results are missing. Locate/restore them instead of repeating training: '+str(path))
        if d['status'] in ['complete','failed']:
            for name,digest in json.loads(d['artifacts_json']).items():
                if not (path/name).exists() or digest_file(path/name)!=digest:
                    raise ValueError('Registered artifact changed; investigate instead of silently retraining: '+str(path/name))
        return d

    def claim(self,key,identity,suggested):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row=self.db.execute('SELECT * FROM runs WHERE key=?',(key,)).fetchone()
            if row:
                owner=row['owner_pid']
                if owner and owner!=os.getpid():
                    try:os.kill(owner,0)
                    except ProcessLookupError:pass
                    except PermissionError:raise RuntimeError('Another process may own this run')
                    else:raise RuntimeError('Another process owns this exact experiment; no duplicate launched')
                path=Path(row['path'])
            else:
                path=Path(suggested).resolve()
                self.db.execute('INSERT INTO runs(key,path,status,identity_json,owner_pid,updated_utc) VALUES(?,?,?,?,?,?)',
                    (key,str(path),'reserved',json.dumps(identity,sort_keys=True),None,self.now()))
            self.db.execute('UPDATE runs SET owner_pid=?,updated_utc=? WHERE key=?',(os.getpid(),self.now(),key))
            self.event(key,'claimed',path);self.db.commit();return path
        except Exception:self.db.rollback();raise

    def record(self,path):
        path=Path(path).resolve();m=json.loads((path/'manifest.json').read_text())
        key,identity=scientific_identity(m['config'],m['job'],m['data_identity']['artifacts_sha256'],m['source_sha256'],m['hardware'])
        status='complete' if (path/'COMPLETE').exists() else 'failed' if (path/'FAILED').exists() else m.get('status','unknown_in_progress')
        artifacts={n:digest_file(path/n) for n in ['manifest.json','metrics.csv','checkpoint.pt'] if (path/n).exists()} if status in ['complete','failed'] else {}
        old=self.db.execute('SELECT path,status FROM runs WHERE key=?',(key,)).fetchone()
        if old and Path(old['path'])==path and old['status'] in ['complete','failed']:
            self.lookup(key);return key
        if old and Path(old['path'])!=path:
            self.event(key,'duplicate_archive_detected',str(path));self.db.commit()
            return key  # Preserve both on disk; do not replace the canonical existing result.
        self.db.execute('''INSERT INTO runs(key,path,status,identity_json,owner_pid,artifacts_json,updated_utc)
            VALUES(?,?,?,?,NULL,?,?) ON CONFLICT(key) DO UPDATE SET status=excluded.status,owner_pid=NULL,
            artifacts_json=excluded.artifacts_json,updated_utc=excluded.updated_utc''',
            (key,str(path),status,json.dumps(identity,sort_keys=True),json.dumps(artifacts,sort_keys=True),self.now()))
        self.event(key,'recorded_'+status,path);self.db.commit();return key

    def use(self,key,purpose):
        self.db.execute('INSERT OR IGNORE INTO usages(key,purpose) VALUES(?,?)',(key,purpose))
        self.event(key,'used',purpose);self.db.commit()

    def measurement(self,signature):
        row=self.db.execute('SELECT result_json,origin FROM measurements WHERE signature=?',(signature,)).fetchone()
        return (json.loads(row[0]),row[1]) if row else None

    def save_measurement(self,signature,result,origin):
        self.db.execute('INSERT OR IGNORE INTO measurements VALUES(?,?,?)',(signature,json.dumps(result,sort_keys=True),str(origin)));self.db.commit()

    def scan(self,folder):
        for p in Path(folder).rglob('manifest.json'):
            if 'source' in p.parts or 'milestones' in p.parts:continue
            try:m=json.loads(p.read_text())
            except (ValueError,OSError):continue
            if all(k in m for k in ['job','config','data_identity','source_sha256','hardware']):
                # Never overwrite a live owner's lease during a catalog refresh.
                key,_=scientific_identity(m['config'],m['job'],m['data_identity']['artifacts_sha256'],m['source_sha256'],m['hardware'])
                old=self.db.execute('SELECT owner_pid,status,path FROM runs WHERE key=?',(key,)).fetchone()
                if old and old['owner_pid']:continue
                if old and old['status'] in ['complete','failed'] and Path(old['path'])==p.parent.resolve():
                    self.lookup(key);continue
                self.record(p.parent)

    def rows(self):
        result=[]
        for row in self.db.execute('SELECT * FROM runs ORDER BY updated_utc'):
            r=dict(row);r['usages']=[u[0] for u in self.db.execute('SELECT purpose FROM usages WHERE key=? ORDER BY purpose',(r['key'],))]
            result.append(r)
        return result
