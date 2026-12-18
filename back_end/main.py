"""FastAPI entry point for Booking Insight."""
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from . import ml_service as s
app=FastAPI(title='Booking Insight')
@app.exception_handler(s.ServiceError)
async def errors(request, exc): return JSONResponse({'error':str(exc)},status_code=exc.status)
@app.get('/api/health')
def health(): return {'status':'ok'}
@app.get('/api/datasets/{key}')
def dataset(key:str): return s.summary(key)
@app.post('/api/datasets/upload')
async def upload(request:Request):
    chunks=bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks)>s.MAX_UPLOAD: raise s.ServiceError('CSV exceeds 30 MB.',413)
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(s.upload_bytes,bytes(chunks))
@app.get('/api/models/{key}')
def models(key:str): return s.catalog(key)
@app.post('/api/train/{key}/{name}')
def train(key:str,name:str): return s.start_train(key,name)
@app.get('/api/jobs/{job}')
def job(job:str): return s.job_status(job)
@app.get('/api/results/{key}/{name}')
def result(key:str,name:str,source:str='auto'): return s.detail(key,name,source)
@app.get('/api/importance/{key}/{name}')
def importance(key:str,name:str,source:str='auto'): return s.importance(key,name,source)
@app.post('/api/predict/{key}/{name}')
def predict(key:str,name:str,body:dict): return s.predict(key,name,body.get('features'),body.get('source','auto'))
dist=s.ROOT/'front_end/dist'
if (dist/'assets').exists(): app.mount('/assets',StaticFiles(directory=dist/'assets'),name='assets')
@app.get('/')
def home():
    if (dist/'index.html').exists(): return FileResponse(dist/'index.html')
    return {'message':'Backend ready. Start Vite or build the React frontend.'}
