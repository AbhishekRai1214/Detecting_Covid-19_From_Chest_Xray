import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowDown, ArrowRight, ArrowUpRight, CircleAlert, ImageIcon, Layers3, ScanLine,
  ShieldCheck, SlidersHorizontal, UploadCloud, X,
} from 'lucide-react'
import './styles.css'

const sampleUrl = '/sample-xray.jpg'
const sampleCredit = 'https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg'
const maxFileSize = 10 * 1024 * 1024
const labels = { covid: 'COVID', non_covid: 'Non-COVID' }
const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 })

async function responseJson(response) {
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The API could not complete the request.')
  }
  return response.json()
}

function Prediction({ result, modelName, isReference }) {
  return (
    <div className="prediction" aria-live="polite">
      <div className="prediction-header">
        <div>
          <span className="small-label">Model prediction</span>
          <strong>{labels[result.label]}</strong>
        </div>
        <span className="time">{result.processing_ms.toFixed(0)} ms</span>
      </div>
      <div className="scores">
        {Object.entries(labels).map(([key, label]) => (
          <div className="score" key={key}>
            <div><span>{label}</span><strong>{percent.format(result.scores[key])}</strong></div>
            <div className="score-track"><div style={{ width: percent.format(result.scores[key]) }} /></div>
          </div>
        ))}
      </div>
      <p>{modelName} · {result.input_size} × {result.input_size} pixels. Scores are uncalibrated.</p>
      {isReference && <p>The reference image was taken in 2017, before the COVID-19 pandemic. A high COVID score on this image is a model error.</p>}
    </div>
  )
}

function App() {
  const [models, setModels] = useState(null)
  const [modelId, setModelId] = useState('')
  const [connectionError, setConnectionError] = useState('')
  const [file, setFile] = useState(null)
  const referenceFile = useRef(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const fileInput = useRef(null)
  const selectedModel = models?.find((model) => model.id === modelId)
  const anyReady = models?.some((model) => model.ready)

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/models', { signal: controller.signal })
      .then(responseJson)
      .then((available) => {
        if (controller.signal.aborted) return
        setModels(available)
        setModelId((available.find((model) => model.ready) ?? available[0])?.id ?? '')
      })
      .catch((issue) => {
        if (!controller.signal.aborted) setConnectionError(issue.message)
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function selectFile(next) {
    if (!next) return
    setResult(null)
    setError('')
    setFile(null)
    if ((!['image/jpeg', 'image/png'].includes(next.type) && !/\.(png|jpe?g)$/i.test(next.name)) || !next.size) {
      setError('Choose a JPEG or PNG image.')
      return
    }
    if (next.size > maxFileSize) {
      setError('Choose an image up to 10 MB.')
      return
    }
    setFile(next)
  }

  async function loadSample() {
    setBusy('sample')
    setError('')
    try {
      const response = await fetch(sampleUrl)
      if (!response.ok) throw new Error('The reference radiograph is unavailable.')
      const image = await response.blob()
      const sample = new File([image], 'sample-xray.jpg', { type: 'image/jpeg' })
      referenceFile.current = sample
      selectFile(sample)
    } catch (issue) {
      setError(issue.message)
    } finally {
      setBusy('')
    }
  }

  async function predict(event) {
    event.preventDefault()
    if (!file || !selectedModel?.ready || busy) return
    setBusy('prediction')
    setError('')
    setResult(null)
    try {
      const body = new FormData()
      body.append('file', file)
      body.append('model_id', modelId)
      setResult(await responseJson(await fetch('/api/predict', { method: 'POST', body })))
    } catch (issue) {
      setError(issue.message)
    } finally {
      setBusy('')
    }
  }

  return (
    <>
      <header className="site-header">
        <div className="page-width header-inner">
          <a href="#top" className="brand"><span className="brand-icon"><ScanLine size={20} /></span>Radiograph Lab</a>
          <nav aria-label="Main navigation">
            <a href="#workbench" aria-current="page">Workbench</a>
            <a href="#method">How it works</a>
            <a className="docs" href="/docs">API docs <ArrowUpRight size={14} /></a>
          </nav>
        </div>
      </header>

      <main className="page-width" id="top">
        <section className="hero" aria-labelledby="title">
          <div className="hero-copy">
            <span className="eyebrow"><span /> Project 1 · Deep learning</span>
            <h1 id="title">Chest X-ray <em>classifier</em></h1>
            <p>Explore how a convolutional neural network classifies chest radiographs into COVID and non-COVID dataset categories.</p>
          </div>
          <div className="purpose"><ShieldCheck size={18} /><span>For education and research only</span></div>
        </section>

        <section className="workbench" id="workbench" aria-label="Classification workbench">
          <figure className="viewer">
            <div className="viewer-head">
              <span><ScanLine size={17} /> Radiograph viewer</span>
              <span className="viewer-type">{file ? 'Selected image' : 'Reference image'}</span>
            </div>
            <div className="image-stage">
              <span className="corner top left" /><span className="corner top right" />
              <span className="corner bottom left" /><span className="corner bottom right" />
              <img src={preview || sampleUrl} alt={file ? 'Selected image preview' : 'A frontal reference chest radiograph'} />
            </div>
            <figcaption>
              <span><ImageIcon size={16} /> {file?.name ?? 'Frontal chest radiograph'}</span>
              {file ? (
                <button type="button" disabled={Boolean(busy)} onClick={() => { setFile(null); setError(''); setResult(null) }} aria-label="Remove selected image"><X size={17} /></button>
              ) : <a href={sampleCredit} target="_blank" rel="noreferrer">Image source <ArrowUpRight size={13} /></a>}
            </figcaption>
          </figure>

          <form className="controls" onSubmit={predict}>
            <div className="control-heading">
              <span className="control-icon"><SlidersHorizontal size={21} /></span>
              <div><h2>Run a prediction</h2><p>Choose an image and a trained model.</p></div>
            </div>
            <div className={`drop-zone${dragging ? ' dragging' : ''}`}
              onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault()
                setDragging(false)
                if (!busy) selectFile(event.dataTransfer.files[0])
              }}>
              <UploadCloud size={26} />
              <div><strong>{file ? 'Image selected' : 'Drop a chest X-ray here'}</strong><p>JPG or PNG · Up to 10 MB</p></div>
              <input type="file" ref={fileInput} hidden accept="image/jpeg,image/png"
                onChange={(event) => { selectFile(event.target.files[0]); event.target.value = '' }} />
              <button type="button" className="browse" disabled={Boolean(busy)} onClick={() => fileInput.current?.click()}>
                {file ? 'Change image' : 'Browse files'}
              </button>
            </div>
            <button type="button" className="sample-button" disabled={Boolean(busy)} onClick={loadSample}>
              <ImageIcon size={16} /> {busy === 'sample' ? 'Loading sample…' : 'Use reference image'} <ArrowUpRight size={14} />
            </button>

            <div className="model-field">
              <label htmlFor="model">CNN model</label>
              <div className="select-wrap">
                <Layers3 size={17} />
                <select id="model" value={modelId} onChange={(event) => { setModelId(event.target.value); setResult(null); setError('') }} disabled={!anyReady || Boolean(busy)}>
                  {!models && <option value="">{connectionError ? 'API unavailable' : 'Connecting to API…'}</option>}
                  {models?.map((model) => <option key={model.id} value={model.id} disabled={!model.ready}>{model.name}{!model.ready ? ' (needs training)' : ''}</option>)}
                </select>
              </div>
            </div>

            {(error || connectionError || (models && !anyReady)) && <div className="notice" role="alert">
              <CircleAlert size={17} /><span>{error || (connectionError ? 'The API is unavailable. Check the server and reload.' : 'Train a checkpoint and restart the API to enable predictions.')}</span>
            </div>}
            <button type="submit" className="run-button" disabled={!file || !selectedModel?.ready || Boolean(busy)}>
              <span>{busy === 'prediction' ? 'Running prediction…' : 'Classify image'}</span><ArrowRight size={19} />
            </button>
            {result && <Prediction result={result} modelName={selectedModel?.name} isReference={file === referenceFile.current} />}
            {!result && <p className="upload-note">Use de-identified images. The app keeps no upload history.</p>}
          </form>
        </section>

        <section className="method" id="method" aria-labelledby="method-title">
          <div className="method-heading">
            <h2 id="method-title">How it works</h2>
            <a href="https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database">Explore the dataset <ArrowUpRight size={14} /></a>
          </div>
          <div className="method-grid">
            <article><ImageIcon size={21} /><h3>Prepare the image</h3><p>The API decodes the file and resizes it with padding to preserve its proportions.</p></article>
            <article><Layers3 size={21} /><h3>Run the CNN</h3><p>Convolution layers extract features. The classification head turns them into two class scores.</p></article>
            <article><ArrowDown size={21} /><h3>Read the scores</h3><p>The larger score determines the displayed label. Use this workbench to study model behavior.</p></article>
          </div>
        </section>
      </main>
      <footer className="page-width"><span>Radiograph Lab · Project 1</span><span>FastAPI · React · TensorFlow</span></footer>
    </>
  )
}

createRoot(document.getElementById('root')).render(<StrictMode><App /></StrictMode>)
