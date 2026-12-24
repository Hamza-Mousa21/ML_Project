import {useEffect, useState} from 'react'
import './booking.css'
import { authHeaders } from '../session'

const number = new Intl.NumberFormat('en-US')
const percent = value => (value * 100).toFixed(1) + '%'

const GROUPS = [
  ['Booking details', [['hotel','Hotel type'], ['lead_time_group','Time before arrival'], ['market_segment','Market segment'], ['distribution_channel','Distribution channel'], ['deposit_type','Deposit policy'], ['customer_type','Customer type']]],
  ['Arrival & stay', [['arrival_date_year','Arrival year'], ['arrival_date_month','Arrival month'], ['arrival_date_week_number','Arrival week number'], ['arrival_date_day_of_month','Arrival day'], ['total_nights','Total nights'], ['reserved_room_type','Reserved room'], ['meal','Meal plan'], ['adr','Average daily rate']]],
  ['Guest & booking history', [['total_guests','Total guests'], ['country','Country code'], ['is_repeated_guest','Returning guest'], ['previous_cancellations','Previous cancellations'], ['previous_bookings_not_canceled','Previous bookings not canceled'], ['agent','Travel agent ID'], ['company','Company ID']]],
]
function Metric({label,value,sub}) {
  return <div className="bk-metric"><span>{label}</span><strong>{value}</strong>{sub && <small>{sub}</small>}</div>
}
function Chart({title,description,rows,mode='rate'}) {
  const max = mode === 'count' ? Math.max(1,...rows.map(x=>x.count)) : 1
  return <section className="bk-panel bk-chart"><h2>{title}</h2><p className="bk-muted">{description}</p><div className="bk-chartrows">
    {rows.map(row=><div className="bk-chartrow" key={row.label}>
      <div className="bk-barlabel"><span>{row.label}</span><strong>{mode==='count'?number.format(row.count):percent(row.rate)}</strong></div>
      <div className="bk-track"><div className="bk-bar" style={{width:((mode==='count'?row.count/max:row.rate)*100)+'%'}} /></div>
      {mode==='rate' && <small>{number.format(row.count)} bookings · {number.format(row.canceled)} canceled</small>}
    </div>)}
  </div></section>
}
function SeasonalChart({rows}) {
  const max=Math.max(1,...rows.map(r=>r.count))
  return <section className="bk-panel bk-season"><div className="bk-panelhead"><div><h2>Seasonal booking volume</h2><p className="bk-muted">Training records by arrival month · counts</p></div></div>
    <div className="bk-season-scroll"><div className="bk-season-columns">{rows.map(r=><div key={r.label} className="bk-season-item" title={r.label+': '+number.format(r.count)+' bookings'}><strong>{number.format(r.count)}</strong><div className="bk-season-plot"><div className="bk-season-bar" style={{height:r.count/max*100+'%'}}/></div><span>{r.label.slice(0,3)}</span></div>)}</div></div>
  </section>
}
function Exploration({data}) {
  const [by,setBy] = useState('market_segment')
  const choices = {'market_segment':'Market segment','deposit_type':'Deposit policy','customer_type':'Customer type','distribution_channel':'Distribution channel','country':'Country'}
  return <>
    <div className="bk-heading"><div><div className="bk-kicker">Training data · exploratory analysis</div><h1>Booking insights</h1><p>Understand cancellation patterns before making predictions.</p></div><span className="bk-tag">Engineered dataset</span></div>
    <div className="bk-metrics">
      <Metric label="Training bookings" value={number.format(data.count)} sub={number.format(data.test_count)+" held-out test rows"}/>
      <Metric label="Canceled / no-show" value={percent(data.canceled/data.count)} sub={number.format(data.canceled)+' bookings'}/>
      <Metric label="Not canceled" value={percent(1-data.canceled/data.count)} sub={number.format(data.count-data.canceled)+' bookings'}/>
      <Metric label="Input features" value={data.features.length} sub="Known or assumed known at booking"/>
    </div>
    <div className="bk-overview-grid">
      <div className="bk-overview-column">
      <section className="bk-panel bk-target"><h2>Booking outcome</h2><p className="bk-muted">Target class distribution</p><div className="bk-donut" style={{background:'conic-gradient(#dc805e 0 '+(data.canceled/data.count*100)+'%, #167e77 0 100%)'}}><div><strong>{percent(data.canceled/data.count)}</strong><small>Canceled</small></div></div><div className="bk-legend"><span><i className="bk-dot orange"/>Canceled / no-show</span><b>{number.format(data.canceled)}</b></div><div className="bk-legend"><span><i className="bk-dot teal"/>Not canceled</span><b>{number.format(data.count-data.canceled)}</b></div></section>
      <Chart title="Cancellation by hotel" description="Cancellation rate by hotel category" rows={data.charts.hotel}/>
      <section className="bk-panel bk-insight-panel"><h2>Operational interpretation</h2><ul className="bk-insights"><li><strong>Class imbalance</strong><span>Accuracy alone is not enough to evaluate cancellation predictions.</span></li><li><strong>Booking patterns</strong><span>Booking windows and channels identify groups to investigate, not causal effects.</span></li><li><strong>Training-only analysis</strong><span>The test set is kept separate from the analysis.</span></li><li><strong>Historical data</strong><span>Observed rates are not guaranteed future hotel occupancy.</span></li></ul></section>
      </div>
      <div className="bk-overview-column">
      <Chart title="Cancellation by lead time" description="Cancellation rate within each booking window" rows={data.charts.lead_time_group}/>
      <section className="bk-panel"><div className="bk-panelhead"><div><h2>Cancellation by category</h2><p className="bk-muted">Most frequent categories with at least 30 bookings (up to eight).</p></div><select aria-label="Category to explore" value={by} onChange={e=>setBy(e.target.value)}>{Object.entries(choices).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></div><div className="bk-chartrows">{data.charts[by].map(row=><div className="bk-chartrow" key={row.label}><div className="bk-barlabel"><span>{row.label}</span><strong>{percent(row.rate)}</strong></div><div className="bk-track"><div className="bk-bar" style={{width:percent(row.rate)}}/></div><small>{number.format(row.count)} bookings</small></div>)}</div></section>
      </div>
    </div>
    <SeasonalChart rows={data.charts.arrival_date_month}/>

    <details className="bk-panel bk-schema"><summary>Dataset schema · {data.features.length} input features</summary><div>{data.features.map(f=><code key={f}>{f}</code>)}</div><p className="bk-muted">Source: {data.name} · target: is_canceled</p></details>
  </>
}
const fieldHints={arrival_date_week_number:"Use the dataset's recorded week number.",meal:'BB: bed & breakfast; HB: half board; FB: full board; SC: self catering.',distribution_channel:'TA/TO: travel agent / tour operator.',adr:'Average daily rate.'}
function Prediction({data, models}) {
  const [values,setValues]=useState({})
  const [exampleUsed,setExampleUsed]=useState(false)
  const available=models.filter(m=>m.saved)
  const [model,setModel]=useState(available[0]?.id||'')
  useEffect(()=>{if(!available.some(m=>m.id===model))setModel(available[0]?.id||'')},[models,model])
  const [state,setState]=useState({kind:'idle'})
  const [loading,setLoading]=useState(false)
  const edit=(key,value)=>{setExampleUsed(false);setValues(old=>({...old,[key]:value}));setState({kind:'idle'})}
  const fill=()=>{setExampleUsed(true);setValues(Object.fromEntries(data.features.map(key=>[key,String(data.fields[key].example)])));setState({kind:'idle'})}
  const completed=data.features.filter(key=>values[key]!==undefined&&values[key]!=='').length
  const submit=async event=>{
    event.preventDefault()
    const features={}
    for(const key of data.features){
      const field=data.fields[key], raw=values[key]
      if(raw===undefined || raw===''){setState({kind:'error',message:'Please complete all booking fields.'});return}
      features[key]=field.kind==='number'?Number(raw):raw
      if(field.kind==='number' && (!Number.isFinite(features[key]) || (field.integer && !Number.isInteger(features[key])))){setState({kind:'error',message:'Check the numeric booking inputs.'});return}
    }
    const months=['January','February','March','April','May','June','July','August','September','October','November','December']
    const maxDay=new Date(features.arrival_date_year,months.indexOf(features.arrival_date_month)+1,0).getDate()
    if(features.arrival_date_day_of_month>maxDay){setState({kind:'error',message:'The selected arrival day does not exist in this month.'});return}
    setLoading(true);setState({kind:'idle'})
    try{
      const response=await fetch('/api/admin/lab/predict/'+data.id+'/'+model,{method:'POST',headers:{'Content-Type':'application/json',...authHeaders()},body:JSON.stringify({features}),signal:AbortSignal.timeout(20000)})
      if(!response.ok){const err=await response.json();throw new Error(err.error||'Prediction request failed.')}
      const result=await response.json()
      if(![0,1].includes(result.prediction)||(result.score_kind==='decision_margin'?!Number.isFinite(result.decision_score):typeof result.probability!=='number'||!Number.isFinite(result.probability)||result.probability<0||result.probability>1))throw new Error('Unexpected prediction response. Check the API contract.')
      setState({kind:'success',result, model})
    }catch(error){setState({kind:'error',message:error instanceof TypeError?'Prediction API is unavailable. Start the backend and check its URL and CORS configuration.':error.message})}finally{setLoading(false)}
  }
  return <>
    <div className="bk-heading"><div><div className="bk-kicker">Booking-time classification</div><h1>Predict cancellation</h1><p>Enter known booking details to request a prediction from a trained model.</p></div><button className="bk-secondary" disabled={loading} onClick={fill}>Use example values</button></div>
    <div className="bk-predgrid">
      <form onSubmit={submit} className="bk-form">
        <div className="bk-panel bk-form-progress"><div className="bk-barlabel"><strong>Booking details</strong><span>{completed} / {data.features.length} fields completed</span></div><div className="bk-track" role="progressbar" aria-label="Completed fields" aria-valuenow={completed} aria-valuemin={0} aria-valuemax={data.features.length}><div className="bk-bar" style={{width:(completed/data.features.length*100)+'%'}}/></div>{exampleUsed&&<p className="bk-muted bk-example-note">Example values combine training medians and modes; they are illustrative, not a single observed reservation. Verify the dates before using for a real booking.</p>}</div>
        {GROUPS.map(([name,fields])=><fieldset className="bk-panel" key={name} disabled={loading}><legend>{name}</legend><div className="bk-fields">{fields.map(([key,label])=>{
          const field=data.fields[key]
          return <label key={key}>{label}{key==='is_repeated_guest'?<select required value={values[key]??''} onChange={e=>edit(key,e.target.value)}><option value="">Select guest type</option><option value="0">No — first-time guest</option><option value="1">Yes — returning guest</option></select>:field.kind==='category'?<select required value={values[key]??''} onChange={e=>edit(key,e.target.value)}><option value="">Select {label.toLowerCase()}</option>{field.options.map(option=><option key={option} value={option}>{option}</option>)}</select>:<input required type="number" step={field.integer?1:'any'} min={field.minAllowed} max={field.maxAllowed??undefined} value={values[key]??''} onChange={e=>edit(key,e.target.value)} placeholder={String(field.example)}/>}{fieldHints[key]&&<small className="bk-fieldhint">{fieldHints[key]}</small>}</label>
        })}</div></fieldset>)}
        <div className="bk-actions"><button className="bk-secondary" type="button" disabled={loading} onClick={()=>{setExampleUsed(false);setValues({});setState({kind:'idle'})}}>Clear form</button><button className="bk-primary" type="submit" disabled={loading||!model}>{loading?'Predicting…':'Predict cancellation'}</button></div>
      </form>
      <aside className="bk-resultcol"><section className="bk-panel"><h2>Prediction model</h2><p className="bk-muted">Saved pipelines trained on engineered inputs.</p><label className="bk-model">Model<select value={model} disabled={loading} onChange={e=>{setModel(e.target.value);setState({kind:'idle'})}}>{!available.length&&<option value="">Train or load a model first</option>}{available.map(m=><option value={m.id} key={m.id}>{m.label}</option>)}</select></label></section>
      <section className="bk-panel bk-result" aria-live="polite"><h2>Prediction result</h2>{state.kind==='success'?<><span className={'bk-resultbadge '+(state.result.prediction?'risk':'safe')}>{state.result.prediction?'Canceled / no-show predicted':'Not canceled predicted'}</span>{state.result.score_kind==='decision_margin'?<><strong className="bk-prob">{state.result.decision_score.toFixed(3)}</strong><p className="bk-muted">SVM decision margin: positive indicates cancellation. This is not a probability.</p></>:<><strong className="bk-prob">{percent(state.result.probability)}</strong><div className="bk-track bk-prob-track" aria-hidden="true"><div className={'bk-bar '+(state.result.prediction?'bk-risk-bar':'')} style={{width:(state.result.probability*100)+'%'}}/></div><p className="bk-muted">Model-estimated cancellation probability (class 1). Not a guaranteed outcome.</p></>}<small className="bk-result-model">Model: {models.find(m=>m.id===state.model)?.label||state.model}</small></>:state.kind==='error'?<div className="bk-error" role="alert">{state.message}</div>:<p className="bk-empty">{loading?'Requesting prediction…':'Complete the form and select Predict cancellation to view a result.'}</p>}</section>
      <section className="bk-panel"><h2>Responsible use</h2><p className="bk-muted">The estimate is a decision-support signal, not a reason to cancel a reservation automatically. Predictions on bookings outside the historical training period may be less reliable.</p></section></aside>
    </div>
  </>
}
async function api(path,options) {
  const r=await fetch('/api/admin/lab'+path,{...options,headers:{...options?.headers,...authHeaders()}})
  const j=await r.json().catch(()=>({error:'Invalid response from backend.'}))
  if(!r.ok)throw new Error(j.error||j.detail||'Request failed ('+r.status+').')
  return j
}
const fmt=v=>typeof v==='number'?v.toFixed(4):'—'
const scoreFields=['accuracy','precision','recall','f1','f2','roc_auc']
const metricLabels={accuracy:'Accuracy',precision:'Precision',recall:'Recall',f1:'F1',f2:'F2',roc_auc:'ROC AUC'}
const validMetric=v=>typeof v==='number'&&Number.isFinite(v)
function comparisonCsv(data,models,source){
  const header=['dataset','result_source','model','status','feature_variant',...scoreFields.flatMap(k=>['cv_'+k+'_mean','cv_'+k+'_std']),...scoreFields.map(k=>'test_'+k)]
  const cells=models.map(m=>{
    const r=source==='run'?m.run:m.archive
    const comparable=r?.variant==='engineered'
    return [data.name,source==='run'?'app experiment':'team notebook',m.label,comparable?'available':r?'different/unverified features':'pending',r?.variant??'',...scoreFields.flatMap(k=>[comparable&&validMetric(r.cv?.[k]?.mean)?r.cv[k].mean:'',comparable&&validMetric(r.cv?.[k]?.std)?r.cv[k].std:'']),...scoreFields.map(k=>comparable&&validMetric(r.test?.[k])?r.test[k]:'')]
  })
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"'
  return [header,...cells].map(row=>row.map(quote).join(',')).join('\r\n')
}
function downloadComparison(data,models,source){
  const blob=new Blob(['\ufeff',comparisonCsv(data,models,source)],{type:'text/csv;charset=utf-8;'})
  const url=URL.createObjectURL(blob)
  const a=document.createElement('a')
  a.href=url
  a.download='booking-model-comparison-'+(source==='run'?'app':'notebook')+'.csv'
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
function MetricComparison({rows,source}){
  const [metric,setMetric]=useState('f1')
  const [split,setSplit]=useState('cv')
  const score=r=>split==='cv'?r.cv?.[metric]?.mean:r.test?.[metric]
  return <section className="bk-panel bk-comparechart"><div className="bk-panelhead bk-metric-controls"><div><h2>Compare metrics</h2><p className="bk-muted">{source==='run'?'Fixed app experiments':'Team notebook results'} · {split==='cv'?'training cross-validation mean':'held-out test scores (reporting only)'}</p></div><div className="bk-chart-controls"><label>Evaluation set<select value={split} onChange={e=>setSplit(e.target.value)}><option value="cv">Cross-validation</option><option value="test">Test set</option></select></label><label>Metric<select value={metric} onChange={e=>setMetric(e.target.value)}>{scoreFields.map(k=><option key={k} value={k}>{metricLabels[k]}</option>)}</select></label></div></div>
    <div className="bk-metric-axis" aria-hidden="true"><span>0.00</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00</span></div>
    {rows.length?rows.map(({label,r})=>{const v=score(r);return <div className="bk-chartrow" key={label}><div className="bk-barlabel"><span>{label}</span><strong>{fmt(v)}{split==='cv'&&validMetric(r.cv?.[metric]?.std)?' ± '+fmt(r.cv[metric].std):''}</strong></div>{validMetric(v)?<div className="bk-track"><div className="bk-bar" style={{width:Math.max(0,Math.min(1,v))*100+'%'}}/></div>:<div className="bk-no-score">Not available</div>}</div>}):<p className="bk-empty">No comparable results available.</p>}
    <p className="bk-muted">Model selection remains based on CV F1. Test metrics are descriptive, not tuning criteria.</p>
  </section>
}
function DataSource({data,onChange}) {
  const [error,setError]=useState(''),[busy,setBusy]=useState(false)
  async function upload(e){
    const f=e.target.files?.[0]; if(!f)return
    setError('');setBusy(true)
    try{onChange(await api('/datasets/upload',{method:'POST',headers:{'Content-Type':'text/csv'},body:f}))}
    catch(e){setError(e.message)}finally{setBusy(false)}
  }
  return <section className="bk-panel bk-source"><div><strong>{data.name}</strong><p className="bk-muted">80/20 stratified split · seed 42 · 5-fold CV · F1 selection</p></div><div className="bk-actions"><button className="bk-secondary" disabled={busy} onClick={async()=>{try{onChange(await api('/datasets/official'));setError('')}catch(e){setError(e.message)}}}>Official dataset</button><label className="bk-primary bk-upload">{busy?'Validating…':'Upload engineered CSV'}<input type="file" accept=".csv,text/csv" disabled={busy} onChange={upload}/></label></div>{error&&<div className="bk-error" role="alert">{error}</div>}<details><summary>CSV requirements &amp; preprocessing</summary><p className="bk-muted">Exactly the 21 engineered hotel columns plus is_canceled (0/1). Uploaded data uses exact deduplication, stratified 80/20, and training-fold median/category imputation, scaling and one-hot encoding. No arbitrary datasets or post-booking columns. Official data uses the team's prepared split.</p>{data.duplicates_removed>0&&<p>Removed {data.duplicates_removed} exact duplicate rows from upload.</p>}<p>Missing training values: {Object.values(data.missing||{}).reduce((a,b)=>a+b,0)}</p></details></section>
}
function Roc({roc,auc}){
  if(!roc?.fpr?.length||roc.fpr.length!==roc.tpr?.length)return <p className="bk-empty">ROC coordinates not available for this archived result. Load a compatible saved model or run the fixed experiment.</p>
  const points=roc.fpr.map((v,i)=>(48+v*280)+','+(310-roc.tpr[i]*280)).join(' ')
  return <div className="bk-roc"><svg viewBox="0 0 365 355" role="img" aria-label="ROC curve"><rect x="48" y="30" width="280" height="280" fill="#f6faf8" stroke="#cddbd5"/>{[0,.25,.5,.75,1].map(v=><g key={v}><line x1={48+v*280} x2={48+v*280} y1="30" y2="310" stroke="#e1e9e5"/><line x1="48" x2="328" y1={310-v*280} y2={310-v*280} stroke="#e1e9e5"/><text x={48+v*280} y="328" textAnchor="middle">{v}</text><text x="39" y={314-v*280} textAnchor="end">{v}</text></g>)}<line x1="48" y1="310" x2="328" y2="30" stroke="#95a8a0" strokeDasharray="5 5"/><polyline points={points} fill="none" stroke="#167e77" strokeWidth="2.8"/><text x="188" y="350" textAnchor="middle">False positive rate</text><text x="13" y="170" textAnchor="middle" transform="rotate(-90 13 170)">True positive rate</text></svg><p>ROC AUC: <strong>{fmt(auc)}</strong></p></div>
}
function Results({result, onImportance, importance, importanceBusy}){
  if(!result)return null
  const cm=result.test?.confusion_matrix
  const values=result.cv||{}
  return <div className="bk-results">
    <section className="bk-panel"><div className="bk-panelhead"><div><h2>{result.label} — performance</h2><p className="bk-muted">{result.source} · {result.variant} features · positive class: cancellation</p></div><span className="bk-tag">{result.best_parameters?'Parameters recorded':'Tuning not recorded'}</span></div>
      <div className="bk-tablewrap"><table><thead><tr><th>Metric</th><th>CV mean</th><th>CV std</th><th>Test</th></tr></thead><tbody>{scoreFields.map(k=><tr key={k}><td>{k.replace('_',' ').toUpperCase()}</td><td>{fmt(values[k]?.mean)}</td><td>{fmt(values[k]?.std)}</td><td>{fmt(result.test?.[k])}</td></tr>)}</tbody></table></div>
      <h3 className="bk-subheading">Best parameters</h3>{result.best_parameters&&Object.keys(result.best_parameters).length?<div className="bk-tablewrap bk-params"><table><thead><tr><th>Parameter</th><th>Selected value</th></tr></thead><tbody>{Object.entries(result.best_parameters).map(([name,value])=><tr key={name}><td><code>{name}</code></td><td>{typeof value==='string'?value:JSON.stringify(value)}</td></tr>)}</tbody></table></div>:<p className="bk-muted">Not present in the saved notebook JSON. No parameters inferred.</p>}{result.note&&<p className="bk-error">{result.note}</p>}
    </section>
    <div className="bk-grid">
      <section className="bk-panel"><h2>Confusion matrix</h2><p className="bk-muted">Rows: actual · columns: predicted</p>{cm?.length===2?<><div className="bk-matrix"><span></span><span>Not canceled</span><span>Canceled</span><span>Not canceled</span><div className="bk-good"><b>{number.format(cm[0][0])}</b>TN</div><div className="bk-bad"><b>{number.format(cm[0][1])}</b>FP</div><span>Canceled</span><div className="bk-bad"><b>{number.format(cm[1][0])}</b>FN</div><div className="bk-good"><b>{number.format(cm[1][1])}</b>TP</div></div><p className="bk-muted">{number.format(cm[1][1])} cancellations detected; {number.format(cm[1][0])} missed; {number.format(cm[0][1])} false alerts.</p></>:<p>Not recorded.</p>}</section>
      <section className="bk-panel"><h2>ROC curve</h2><Roc roc={result.roc} auc={result.test?.roc_auc}/></section>
    </div>
    <section className="bk-panel"><div className="bk-panelhead"><div><h2>Feature importance</h2><p className="bk-muted">Permutation importance on training data. Positive values indicate F1 decreases when shuffled.</p></div><button className="bk-secondary" onClick={onImportance} disabled={importanceBusy||!result.saved}>{importanceBusy?'Computing…':'Calculate importance'}</button></div>{importance?<><p className="bk-muted">{importance.method}</p>{importance.features.slice(0,12).map(f=><div className="bk-chartrow" key={f.feature}><div className="bk-barlabel"><span>{f.feature}</span><strong>{fmt(f.importance)}</strong></div><div className="bk-track"><div className="bk-bar" style={{width:Math.max(0,f.importance)/Math.max(.001,...importance.features.map(x=>x.importance))*100+'%'}}/></div></div>)}</>:<p className="bk-muted">Requires a compatible trained pipeline.</p>}</section>
  </div>
}
function Experiments({data,models,refresh,job,setJob}){
  const [selected,setSelected]=useState('decision_tree'),[source,setSource]=useState('auto'),[result,setResult]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[imp,setImp]=useState(null),[impBusy,setImpBusy]=useState(false)
  const m=models.find(x=>x.id===selected)
  async function load(name=selected,src=source){
    setError('');setResult(null);setImp(null);setBusy(true)
    try{setResult(await api('/results/'+data.id+'/'+name+'?source='+encodeURIComponent(src)))}catch(e){setError(e.message)}finally{setBusy(false)}
  }
  useEffect(()=>{setResult(null);setImp(null);setError('')},[selected,source,data.id])
  async function train(){
    setError('');setResult(null);setImp(null)
    try{const j=await api('/train/'+data.id+'/'+selected,{method:'POST'});setJob({...j,state:'queued',model:selected,dataset:data.id})}catch(e){setError(e.message)}
  }
  async function getImportance(){
    setError('');setImpBusy(true)
    try{setImp(await api('/importance/'+data.id+'/'+result.id+'?source='+encodeURIComponent(result.source)))}catch(e){setError(e.message)}finally{setImpBusy(false)}
  }
  const active=job&&['queued','running'].includes(job.state)
  return <><div className="bk-heading"><div><div className="bk-kicker">Model development</div><h1>Train &amp; evaluate</h1><p>Load existing results or run a fixed, reproducible training experiment.</p></div></div>
    <section className="bk-panel bk-training"><div className="bk-fields"><label>Model<select value={selected} onChange={e=>setSelected(e.target.value)}>{models.map(m=><option key={m.id} value={m.id}>{m.label}</option>)}</select></label><label>Result source<select value={source} onChange={e=>setSource(e.target.value)}><option value="auto">Latest available</option><option value="notebook">Team notebook</option><option value="app experiment">App experiment</option></select></label></div><p className="bk-muted">Training uses 5-fold stratified cross-validation and a fixed parameter grid, refits by F1, and then evaluates the held-out set. Official notebook test results have already been viewed; a rerun is not an independent unseen evaluation. Do not use test results to choose parameters.</p><div className="bk-actions"><button className="bk-secondary" disabled={busy||!m||(source==='notebook'?!m.archive:source==='app experiment'?!m.run:!m.archive&&!m.run)} onClick={()=>load()}>{busy?'Loading…':'Load results'}</button><button className="bk-primary" disabled={!!active||!!m?.run} onClick={train}>{m?.run?'Experiment saved':'Train fixed experiment'}</button></div>
      {job?.dataset===data.id&&<p className="bk-job" role="status">{job.model}: {job.state}{job.error?' — '+job.error:''}{job.state==='done'&&<button className="bk-secondary" onClick={()=>{setSelected(job.model);setSource('auto');setTimeout(()=>load(job.model,'auto'),0);refresh()}}>View result</button>}</p>}{error&&<p className="bk-error" role="alert">{error}</p>}
    </section><Results result={result} onImportance={getImportance} importance={imp} importanceBusy={impBusy}/></>
}
function Compare({data,models}){
  const [source,setSource]=useState(data.id==='official'?'notebook':'run')
  const [bestImp,setBestImp]=useState(null),[impError,setImpError]=useState(''),[impBusy,setImpBusy]=useState(false)
  useEffect(()=>{if(data.id!=='official')setSource('run')},[data.id])
  const rows=models.map(m=>({label:m.label,r:source==='run'?m.run:m.archive})).filter(x=>x.r?.variant==='engineered')
  const ranked=rows.filter(x=>typeof x.r.cv?.f1?.mean==='number').sort((a,b)=>b.r.cv.f1.mean-a.r.cv.f1.mean)
  const best=ranked[0]
  useEffect(()=>{setBestImp(null);setImpError('')},[source,data.id,best?.r.id])
  async function showBestImportance(){
    setImpBusy(true);setImpError('')
    try{setBestImp(await api('/importance/'+data.id+'/'+best.r.id+'?source='+encodeURIComponent(source==='run'?'app experiment':'notebook')))}catch(e){setImpError(e.message)}finally{setImpBusy(false)}
  }
  return <><div className="bk-heading"><div><div className="bk-kicker">Model comparison</div><h1>Compare performance</h1><p>Rank by training cross-validation F1, not test performance.</p></div><select aria-label="Comparison source" value={source} onChange={e=>setSource(e.target.value)}>{data.id==='official'&&<option value="notebook">Team notebook results</option>}<option value="run">Fixed app experiments</option></select></div>
    {best&&<div className="bk-panel bk-winner"><div><span className="bk-kicker">Highest available CV F1</span><h2>{best.label}</h2><p className="bk-muted">Best among {ranked.length} comparable available results, not a claim that all models are complete.</p></div><strong>{fmt(best.r.cv.f1.mean)}</strong></div>}
    <section className="bk-panel"><div className="bk-panelhead"><h2>Model results</h2><button className="bk-secondary" disabled={!models.length} onClick={()=>downloadComparison(data,models,source)}>Download CSV</button></div><div className="bk-tablewrap"><table><thead><tr><th>Model</th><th>CV accuracy<br/>mean ± std</th><th>CV F1<br/>mean ± std</th><th>Test accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>F2</th><th>AUC</th></tr></thead><tbody>{models.map(m=>{const r=source==='run'?m.run:m.archive;const comparable=r?.variant==='engineered';return <tr key={m.id} className={best?.r.id===m.id?'bk-best-row':''}><td><strong>{m.label}</strong>{!comparable&&<small className="bk-muted"> · {r?'different/unverified features':'pending'}</small>}</td>{comparable?<><td>{fmt(r.cv?.accuracy?.mean)}<small className="bk-std">± {fmt(r.cv?.accuracy?.std)}</small></td><td><strong>{fmt(r.cv?.f1?.mean)}</strong><small className="bk-std">± {fmt(r.cv?.f1?.std)}</small></td>{scoreFields.map(k=><td key={k}>{fmt(r.test?.[k])}</td>)}</>:<td colSpan="8">Not comparable / not available</td>}</tr>})}</tbody></table></div><p className="bk-muted">Archived models may use different training-data versions and tuning protocols. Naive Bayes and Decision Tree predate the ADR correction; the test set is unchanged. The CV ranking is descriptive, not a controlled comparison. Fixed app runs are separate.</p></section>
    {best&&<section className="bk-panel bk-comparechart"><div className="bk-panelhead"><div><h2>Best available model: feature importance</h2><p className="bk-muted">{best.label} · training-set permutation importance</p></div><button className="bk-secondary" disabled={!best.r.saved||impBusy} onClick={showBestImportance}>{impBusy?'Computing…':'Show importance'}</button></div>{!best.r.saved&&<p className="bk-muted">Compatible saved pipeline unavailable; train it first.</p>}{impError&&<p className="bk-error">{impError}</p>}{bestImp&&bestImp.features.slice(0,10).map(f=><div className="bk-chartrow" key={f.feature}><div className="bk-barlabel"><span>{f.feature}</span><strong>{fmt(f.importance)}</strong></div><div className="bk-track"><div className="bk-bar" style={{width:Math.max(0,f.importance)/Math.max(.001,...bestImp.features.map(x=>x.importance))*100+'%'}}/></div></div>)}</section>}
    <MetricComparison key={data.id+'-'+source} rows={rows} source={source}/>
  </>
}
export default function BookingApp() {
  const [page,setPage]=useState('explore'),[data,setData]=useState(null),[models,setModels]=useState([]),[error,setError]=useState(''),[job,setJob]=useState(null)
  const refresh=async(id=data?.id)=>{if(id)try{setModels(await api('/models/'+id))}catch(e){setError(e.message)}}
  useEffect(()=>{api('/datasets/official').then(setData).catch(e=>setError(e.message))},[])
  useEffect(()=>{if(!data)return;let current=true;setModels([]);api('/models/'+data.id).then(rows=>{if(current)setModels(rows)}).catch(e=>{if(current)setError(e.message)});return()=>{current=false}},[data?.id])
  useEffect(()=>{if(!job||!['queued','running'].includes(job.state))return;const id=setInterval(async()=>{try{const next=await api('/jobs/'+job.job_id);setJob(old=>({...old,...next}));if(next.state==='done'&&data?.id===job.dataset)refresh(data.id)}catch(e){setJob(old=>({...old,state:'error',error:e.message}))}},2500);return()=>clearInterval(id)},[job?.job_id,job?.state,data?.id])
  const nav=[['explore','▥','Data exploration'],['models','◉','Train & evaluate'],['compare','≋','Compare models'],['predict','↗','Prediction']]
  return <div className="bk-app"><aside className="bk-sidebar"><div className="bk-brand"><div className="bk-logo">B</div><div><strong>StaySense AI ML Lab</strong><small>Hotel cancellation ML</small></div></div><nav aria-label="Main navigation">{nav.map(([id,icon,label])=><button key={id} className={page===id?'active':''} aria-current={page===id?'page':undefined} onClick={()=>{setPage(id);window.scrollTo({top:0,behavior:'auto'})}}><span aria-hidden="true">{icon}</span>{label}</button>)}</nav><div className="bk-sidefoot">Machine learning system<br/><small>Booking-time prediction</small></div></aside><main className="bk-main">{error&&<div className="bk-error" role="alert">{error}<button className="bk-secondary" onClick={()=>{setError('');if(!data)api('/datasets/official').then(setData).catch(e=>setError(e.message))}}>Retry / dismiss</button></div>}{!data?<div className="bk-panel">Loading official dataset… Make sure the backend is running.</div>:<>{page==='explore'&&<DataSource data={data} onChange={d=>{setData(d);setError('')}}/>}{page!=='explore'&&<div className="bk-datasetline">Dataset: {data.name} · {number.format(data.count)} train / {number.format(data.test_count)} test</div>}{page==='explore'?<Exploration key={data.id} data={data}/>:page==='models'?<Experiments key={data.id} data={data} models={models} refresh={refresh} job={job} setJob={setJob}/>:page==='compare'?<Compare data={data} models={models}/>:<Prediction key={data.id} data={data} models={models}/>}</>}</main></div>
}
