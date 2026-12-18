"""Desktop-only routes; no remote file inputs or user-supplied output paths."""
import logging, tempfile, uuid, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import cv2
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
import studio_backend as b
from paw_review import load_context
from functools import lru_cache

def create(core):
    web=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    pool=ThreadPoolExecutor(max_workers=1)
    jobs={}
    mutex=threading.Lock()
    @web.middleware('http')
    async def local(request,call_next):
        if not request.url.path.startswith('/classic'):
            origin=request.headers.get('origin')
            if request.url.hostname not in ('127.0.0.1','localhost','::1','testserver') or (origin and urlparse(origin).netloc!=request.headers.get('host')):
                return Response(status_code=403)
            if request.method=='POST' and request.headers.get('x-studio')!='1':return Response(status_code=403)
        return await call_next(request)
    @web.exception_handler(ValueError)
    async def bad(request,exc):return JSONResponse({'detail':str(exc)},400)
    def job(fn):
        token=uuid.uuid4().hex
        with mutex:
            for k in list(jobs):
                if time.time()-jobs[k]['time']>7200 and jobs[k]['status']!='busy':jobs.pop(k)
            jobs[token]=dict(status='busy',text='等待计算',time=time.time())
        def work():
            def stage(text):jobs[token]['text']=text
            try:jobs[token]=dict(status='ready',result=fn(stage),time=time.time())
            except Exception as exc:
                logging.exception('Studio task failed')
                jobs[token]=dict(status='error',text=str(exc)[:460],time=time.time())
        pool.submit(work)
        return dict(job=token)
    @web.get('/')
    def index():return FileResponse(b.HERE/'studio.html',headers={'Cache-Control':'no-store'})
    @web.get('/studio.js')
    def front():return FileResponse(b.HERE/'studio.js',headers={'Cache-Control':'no-store'})
    @web.get('/api/library')
    def library():return b.library()
    @web.get('/api/motion')
    def motion(key:str,vid:str=''):return b.info(key,vid)
    @lru_cache(maxsize=16)
    def frames(key):
        return tuple(load_context(key)['files'])
    @web.get('/api/frame')
    def frame(key:str,i:int):
        files=frames(key)
        if not 0<=i<len(files):raise ValueError('超出帧范围')
        img=cv2.imread(files[i])
        if img is None:raise ValueError('找不到图像')
        if img.shape[1]>960:img=cv2.resize(img,(960,round(img.shape[0]*960/img.shape[1])),interpolation=cv2.INTER_AREA)
        return Response(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,86])[1].tobytes(),media_type='image/jpeg',headers={'Cache-Control':'private, max-age=3600'})
    @web.get('/api/job/{token}')
    def poll(token:str):
        if token not in jobs:raise HTTPException(404,'任务已过期')
        return jobs[token]
    @web.post('/api/generate')
    def generate(file:UploadFile,first:int=1,last:int=0,sam:bool=True):
        name=Path(file.filename or '').name
        if Path(name).suffix.lower() not in ['.mp4','.avi','.mov','.mkv','.webm','.m4v']:raise ValueError('请选择视频文件')
        temp=tempfile.TemporaryDirectory(prefix='studio_upload_',dir=b.OUT)
        path=Path(temp.name)/('input'+Path(name).suffix.lower())
        with path.open('wb') as stream:shutil.copyfileobj(file.file,stream)
        def action(progress):
            with temp:return b.generate(core,path,dict(name=name,first=first,last=last,sam=sam),progress)
        return job(action)
    @web.post('/api/solve')
    def solve(data:dict):return job(lambda progress:b.optimize(data,progress))
    @web.post('/api/bake')
    def bake(data:dict):return job(lambda progress:b.bake(data,progress))
    @web.get('/api/download')
    def download(key:str,vid:str,asset:str,export:str=''):
        _,parent=b.resolve(key)
        if asset in ('blend','report'):
            folder=next((p for p in parent.glob('studio_export_*') if p.name==export),None)
            if not folder or b.read(folder/'origin.json').get('version')!=vid:raise ValueError('导出记录与版本不符')
            path=folder/('Sirius.blend' if asset=='blend' else 'check.json')
        elif vid=='raw':path=next(parent.glob('mocapanything_*.zip'),None)
        else:
            folder=b.version(parent,vid)
            path=next(folder.glob('*.zip'),None) if asset=='zip' else folder/'source_tracks.csv'
        if not path or not path.is_file():raise ValueError('此版本没有该文件')
        return FileResponse(path,filename=vid+'_'+path.name)
    return web

def serve(core,port,host):
    import gradio as gr
    import uvicorn
    web=create(core)
    gr.mount_gradio_app(web,core.demo.queue(max_size=12),path='/classic',css=core.CSS,ssr_mode=False,
        allowed_paths=[core.REPO,core.OUT,core.DSET['zoo']['base'],core.DSET['obj']['base']])
    uvicorn.run(web,host=host,port=port,access_log=False)
