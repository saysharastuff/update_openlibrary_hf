"""One-off, resumable refresh: verified source -> staging -> atomic main commit."""
import argparse,hashlib,importlib.util,json,os,time,traceback
from datetime import datetime,timezone
from pathlib import Path
from huggingface_hub import HfApi,CommitOperationCopy,CommitOperationDelete,CommitOperationAdd,hf_hub_download
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('REFRESH_DATA_DIR', ROOT/'refresh-data'));DATA.mkdir(exist_ok=True)
STATE=DATA/'refresh-state.json';REPO='sayshara/openlibrary';BRANCH='refresh-2026-11-30'
SOURCES={
 'authors':(793263272,'1125f6925b41f06ccb794905f249f89b'),
 'editions':(12739698596,'8f651653d45ebf9b5d6f5eafd7e7d883'),
 'works':(4123004703,'1d4757cb061ec28dc1f62d86b8888246'),
}
def log(text):print(datetime.now(timezone.utc).isoformat(),text,flush=True)
def save():
 tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(STATE)
state=json.loads(STATE.read_text()) if STATE.exists() else {'snapshot':'2026-11-30','started_at':datetime.now(timezone.utc).isoformat(),'collections':{},'generated':[]}
api=HfApi();base=api.dataset_info(REPO).sha
state.setdefault('original_main',base);save()
api.create_branch(repo_id=REPO,repo_type='dataset',branch=BRANCH,exist_ok=True)
api.create_branch(repo_id=REPO,repo_type='dataset',branch='backup/raw',exist_ok=True)
spec=importlib.util.spec_from_file_location('pipeline',ROOT/'openlibrary_pipeline.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

for kind,(size,md5) in SOURCES.items():
 entry=state['collections'].setdefault(kind,{})
 if entry.get('complete'):log(kind+' already staged; skipping');continue
 path=DATA/f'ol_dump_{kind}_latest.txt.gz';partial=Path(str(path)+'.partial')
 if not path.exists():
  import subprocess
  log('Downloading '+kind+' dump')
  subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','5','--retry-delay','10','--connect-timeout','30','--continue-at','-','--output',str(partial),f'https://archive.org/download/ol_dump_2026-11-30/ol_dump_{kind}_2026-11-30.txt.gz'],check=True)
  partial.replace(path)
 if path.stat().st_size!=size:raise RuntimeError(kind+' source size mismatch')
 log('Verifying '+kind+' checksum')
 digest=hashlib.md5();sha=hashlib.sha256()
 with path.open('rb') as f:
  while block:=f.read(8*1024*1024):digest.update(block);sha.update(block)
 if digest.hexdigest()!=md5:raise RuntimeError(kind+' source checksum mismatch')
 entry.update(source_url=f'https://archive.org/download/ol_dump_2026-11-30/ol_dump_{kind}_2026-11-30.txt.gz',compressed_bytes=size,md5=md5,sha256=sha.hexdigest());save()
 if not entry.get('raw_uploaded'):
  log('Archiving raw '+kind+' dump')
  api.upload_file(repo_id=REPO,repo_type='dataset',revision='backup/raw',path_or_fileobj=path,path_in_repo=path.name,commit_message='Archive '+kind+' dump from November 30, 2026')
  entry['raw_uploaded']=True;save()
 rows=0;part_count=0;columns=None
 def stage(local,remote,**kwargs):
  global rows,part_count,columns
  if remote.endswith('.parquet'):
   meta=pq.read_metadata(local);schema=pq.read_schema(local)
   if columns is None:columns=schema
   elif not schema.equals(columns):raise RuntimeError('inconsistent part schemas')
   rows+=meta.num_rows;part_count+=1
   log(f'{kind}: uploading {remote}, {meta.num_rows:,} rows')
  else:log(kind+': uploading '+remote)
  api.upload_file(repo_id=REPO,repo_type='dataset',revision=BRANCH,path_or_fileobj=local,path_in_repo=remote,commit_message='Stage '+remote+' for November 30, 2026 snapshot')
  if remote not in state['generated']:state['generated'].append(remote)
  entry.update(rows=rows,parts=part_count);save()
 m.upload_with_chunks=stage
 m.BATCH_ROWS=10_000
 log('Converting '+kind)
 m.convert_cli(argparse.Namespace(input_file=str(path),config=kind,dry_run=False))
 if not rows or not part_count:raise RuntimeError('empty converted collection '+kind)
 entry.update(complete=True,fields=len(columns),rows=rows,parts=part_count);save()
 log(f'{kind} staged: {rows:,} rows, {part_count} parts, {len(columns)} fields')
 path.unlink()

# Verify every uploaded object's size and footer before publication.
log('Verifying staged Parquet files')
import pyarrow as pa,requests
from huggingface_hub import hf_hub_url,get_token
for kind,entry in state['collections'].items():
 rows=0;schema=None
 for target in sorted(p for p in state['generated'] if p.startswith(kind+'/') and p.endswith('.parquet')):
  # Range reads avoid downloading whole uploaded Parquet files again.
  from huggingface_hub import HfFileSystem
  fs=HfFileSystem()
  with fs.open(f'datasets/{REPO}@{BRANCH}/{target}','rb',block_size=1024*1024) as remote:
   f=pq.ParquetFile(remote);rows+=f.metadata.num_rows
   if schema is None:schema=f.schema_arrow
   elif not schema.equals(f.schema_arrow):raise RuntimeError('remote schema mismatch')
 if rows!=entry['rows']:raise RuntimeError('remote row count mismatch for '+kind)
 log(f'Verified {kind}: {rows:,} uploaded rows')

staging_sha=api.dataset_info(REPO,revision=BRANCH).sha
state['staging_revision']=staging_sha;state['verified_at']=datetime.now(timezone.utc).isoformat();save()
card=Path(hf_hub_download(REPO,'README.md',repo_type='dataset',revision=state['original_main'])).read_text()
card=card.replace('An up‑to‑date, stream‑ready mirror of the official **OpenLibrary** public data dumps, converted to snappy‑compressed Parquet.','A snapshot of the official **OpenLibrary** public data dumps, converted to snappy-compressed Parquet.\n\n**Source snapshot: November 30, 2026.** See `metadata/refresh_manifest.json` for source checksums, record counts, and conversion details. Refreshes are performed explicitly; this is not a live feed.')
card=card.replace('* Top‑level JSON objects from the dump are flattened; nested structures are preserved as JSON‑encoded strings.','* Top-level fields are preserved; nested lists and objects are stored as JSON-encoded strings.\n* Null values do not change inferred field types. Conflicting non-null types are preserved as text; numeric fields otherwise retain their native Arrow types.')
import re
card=re.sub(r'\| `latest_revision` \| double \|[^\n]+', '| `latest_revision` | integer or string | See schemas under `metadata/`. |', card)
summary='\n## Snapshot contents\n\n| Collection | Records | Parquet parts |\n| --- | ---: | ---: |\n'
for kind,entry in state['collections'].items():summary+=f"| {kind} | {entry['rows']:,} | {entry['parts']} |\n"
summary+='\nRaw gzip dumps are preserved on the `backup/raw` branch. Collection schemas and provenance are under `metadata/`. Malformed JSON and non-object records are skipped by the converter.\n'
card+=summary
manifest=dict(state,conversion_commit=os.environ.get('GITHUB_SHA','4e374078aefa2a785fbcbc6d09e7b2b56b59c4bd'),batch_rows=10_000,schema_policy='null-aware inference; conflicting non-null types to text; nested lists and objects to JSON text')
existing=api.list_repo_files(REPO,repo_type='dataset',revision=state['original_main'])
generated=set(state['generated'])
ops=[CommitOperationCopy(src_path_in_repo=p,path_in_repo=p,src_revision=staging_sha) for p in sorted(generated)]
for p in existing:
 if p.endswith('.parquet') and any(p.startswith(k+'/') for k in SOURCES) and p not in generated:ops.append(CommitOperationDelete(path_in_repo=p))
ops.extend([CommitOperationAdd(path_in_repo='README.md',path_or_fileobj=card.encode()),CommitOperationAdd(path_in_repo='metadata/refresh_manifest.json',path_or_fileobj=json.dumps(manifest,indent=2).encode())])
log('Publishing verified snapshot in one commit')
commit=api.create_commit(repo_id=REPO,repo_type='dataset',revision='main',parent_commit=state['original_main'],operations=ops,commit_message='Refresh all Open Library collections from November 30, 2026 dumps')
state['published_commit']=commit.oid;state['published_at']=datetime.now(timezone.utc).isoformat();save();log('PUBLISHED '+commit.oid)
