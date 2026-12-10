import React, {useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';

const classes = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches'];
const names = ['Fissuration', 'Inclusion', 'Taches', 'Piqûres de surface', 'Calamine incrustée', 'Rayures'];
const colors = ['#f97316', '#0ea5e9', '#a855f7', '#10b981', '#ef4444', '#eab308'];

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [confidence, setConfidence] = useState(0.25);
  const [showBoxes, setShowBoxes] = useState(true);
  const [health, setHealth] = useState(null);
  const uploadRef = useRef(null);

  useEffect(() => {fetch('/health').then(r => r.json()).then(setHealth).catch(() => setHealth({model_loaded: false}));}, []);
  useEffect(() => {
    if (!file) {setPreview(''); return;}
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(next) {
    setError(''); setResult(null);
    if (!next) return;
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type)) {
      setFile(null); setError('Choisissez une image JPEG, PNG ou WebP.'); return;
    }
    if (next.size > 8 * 1024 * 1024) {setFile(null); setError('L’image dépasse la limite de 8 Mo.'); return;}
    setFile(next);
  }

  async function loadExample(className) {
    setError(''); setResult(null);
    try {
      const response = await fetch(`/examples/${className}.jpg`);
      if (!response.ok) throw new Error('Exemple indisponible.');
      chooseFile(new File([await response.blob()], `${className}.jpg`, {type: 'image/jpeg'}));
      if (uploadRef.current) uploadRef.current.value = '';
    } catch (e) {setError(e.message);}
  }

  async function inspect() {
    if (!file || busy) return;
    setBusy(true); setError(''); setResult(null);
    try {
      const form = new FormData(); form.append('file', file);
      const response = await fetch(`/predict?confidence=${confidence}`, {method: 'POST', body: form, signal: AbortSignal.timeout(30000)});
      const body = response.headers.get('content-type')?.includes('application/json') ? await response.json() : null;
      if (!response.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : `Erreur serveur HTTP ${response.status}. Réessayez.`);
      if (!body) throw new Error('Réponse API invalide.');
      setResult(body);
    } catch (e) {setError(e.name === 'TimeoutError' ? 'Le délai de 30 secondes est dépassé. Réessayez.' : e instanceof TypeError ? 'API injoignable. Vérifiez le serveur.' : e.message);}
    finally {setBusy(false);}
  }

  function downloadJSON() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'}));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = 'defauts-detectes.json'; anchor.click();
    URL.revokeObjectURL(url);
  }

  return <main>
    <header><div><span className="eyebrow">VISION INDUSTRIELLE · NEU-DET</span><h1>Inspection de surface</h1><p>Détecter, localiser et classifier les défauts sur des images d’acier.</p></div>
      <span className={`status ${health?.model_loaded ? 'ready' : ''}`}>{health === null ? 'Connexion…' : health.model_loaded ? 'Modèle prêt' : 'Modèle indisponible'}</span>
    </header>
    <div className="layout">
      <section className="panel controls"><h2>1. Choisir une image</h2>
        <label className="upload">Importer une image<input ref={uploadRef} type="file" accept="image/jpeg,image/png,image/webp" aria-label="Importer une image" disabled={busy} onChange={e => chooseFile(e.target.files[0])}/></label>
        <p className="small">JPEG, PNG ou WebP · 8 Mo maximum</p>
        <h3>Ou essayer un exemple</h3><div className="examples">{classes.map((c, i) => <button key={c} disabled={busy} className="example" onClick={() => loadExample(c)}>{names[i]}</button>)}</div>
        <label className="slider" htmlFor="confidence">Seuil de confiance <strong>{Math.round(confidence * 100)} %</strong></label>
        <input id="confidence" type="range" min="0.05" max="0.95" step="0.05" value={confidence} disabled={busy} onChange={e => {setConfidence(Number(e.target.value)); setResult(null);}}/>
        <button className="primary" disabled={!file || busy} onClick={inspect}>{busy ? 'Analyse en cours…' : 'Analyser l’image'}</button>
        {error && <p className="error" role="alert">{error}</p>}
        <p className="small note">Domaine : surfaces d’acier NEU-DET. L’absence de boîte ne certifie pas qu’une pièce est saine.</p>
      </section>
      <section className="panel viewer"><div className="viewer-title"><h2>2. Visualiser les défauts</h2><label><input type="checkbox" checked={showBoxes} onChange={e => setShowBoxes(e.target.checked)}/> Afficher les zones</label></div>
        {preview ? <div className="image-frame"><img src={preview} alt="Surface industrielle à inspecter"/>
          {result && showBoxes && <svg data-testid="defect-overlay" viewBox={`0 0 ${result.image_width} ${result.image_height}`} aria-label="Zones défectueuses détectées" role="img">
            {result.detections.map((d, i) => {const [x1, y1, x2, y2] = d.bbox; return <g key={i}>
              <rect data-testid="defect-box" x={x1} y={y1} width={x2 - x1} height={y2 - y1} stroke={colors[d.class_id]} fill="none" strokeWidth="1.7"/>
              <text x={x1 + 1} y={Math.max(9, y1 - 2)} fill={colors[d.class_id]} fontSize="8" fontWeight="700" stroke="#111827" strokeWidth="0.3" paintOrder="stroke">{d.class_name} {Math.round(d.confidence * 100)} %</text>
            </g>;})}
          </svg>}
        </div> : <div className="empty">Importez une image ou choisissez un exemple.</div>}
        {result && <div className="result" aria-live="polite"><div className="result-summary"><strong>{result.count} défaut(s) détecté(s)</strong><span>{result.inference_ms.toFixed(0)} ms</span></div>
          {result.count === 0 ? <p>Aucune détection au seuil choisi. Essayez un seuil plus bas si nécessaire.</p> : <ul>{result.detections.map((d, i) => <li key={i}><span style={{color: colors[d.class_id]}}>●</span> {names[d.class_id]} <strong>{Math.round(d.confidence * 100)} %</strong><small>({d.bbox.map(v => Math.round(v)).join(', ')}) px</small></li>)}</ul>}
          <button onClick={downloadJSON}>Télécharger le résultat JSON</button>
        </div>}
      </section>
    </div>
    <footer>YOLOv8n · 6 catégories de défauts · Coordonnées prédites par le modèle</footer>
  </main>;
}
createRoot(document.getElementById('root')).render(<App/>);
