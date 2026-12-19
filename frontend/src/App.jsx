import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowUpRight, BrainCircuit, Check, ChevronDown, CircleHelp, Clock3, Command, Copy, Gauge, History, Layers3, LoaderCircle, MessageSquareText, Network, RotateCcw, Search, Send, ShieldCheck, Sparkles, Terminal, X } from "lucide-react";

const API_URL = (import.meta.env.VITE_API_URL || "https://bankintent-api.onrender.com").replace(/\/$/, "");
const examples = [
  "I want to check my bank balance",
  "My new card has not arrived yet",
  "I was charged twice for the same transaction",
  "I forgot my PIN and need to reset it"
];

function prettyLabel(label = "") {
  return label.replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
}

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [health, setHealth] = useState("checking");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [showAll, setShowAll] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${API_URL}/health`)
      .then(r => { if (!r.ok) throw new Error("API unavailable"); return r.json(); })
      .then(data => { if (active) setHealth(data.model_loaded ? "online" : "degraded"); })
      .catch(() => { if (active) setHealth("offline"); });
    return () => { active = false; };
  }, []);

  const confidence = result ? Math.round(result.confidence * 1000) / 10 : 0;
  const ranked = useMemo(() => result?.top_3 || [], [result]);

  async function classify(value = text) {
    const query = value.trim();
    if (!query || loading) return;
    setLoading(true); setError(""); setResult(null); setText(query);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: query })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction failed. Please try again.");
      setResult(data);
      setHistory(old => [{ id: Date.now(), text: query, ...data }, ...old].slice(0, 8));
      setHealth("online");
    } catch (e) {
      setError(e.message.includes("Failed to fetch") ? "Could not connect to the API. The free Render service may be waking up. Wait a moment and try again." : e.message);
    } finally { setLoading(false); }
  }

  async function copyResult() {
    if (!result) return;
    await navigator.clipboard.writeText(JSON.stringify({ input: text, ...result }, null, 2));
    setCopied(true); setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" /><div className="ambient ambient-two" />
      <header className="topbar">
        <a className="brand" href="#"><span className="brand-mark"><Network size={19} /></span><span>bank<span className="brand-accent">intent</span></span></a>
        <nav className="nav-links"><a href="#workspace">Workspace</a><a href="#how-it-works">How it works</a><a href="https://github.com/arjunawasthi07/BankIntent" target="_blank" rel="noreferrer">GitHub <ArrowUpRight size={13}/></a></nav>
        <div className="top-status"><span className={`status-dot ${health}`} />{health === "checking" ? "Checking API" : health === "online" ? "API operational" : health === "degraded" ? "Model unavailable" : "API unreachable"}</div>
      </header>

      <main>
        <section className="hero">
          <div className="eyebrow"><span className="eyebrow-line" /> NLP INTELLIGENCE PLATFORM <span className="eyebrow-line" /></div>
          <h1>Understand every<br/><span>banking conversation.</span></h1>
          <p className="hero-copy">Turn customer messages into actionable intent. Powered by a fine-tuned DistilBERT model, optimized with ONNX Runtime.</p>
          <div className="hero-stats">
            <div><strong>77</strong><span>Banking intents</span></div><i />
            <div><strong>92.08%</strong><span>Test accuracy</span></div><i />
            <div><strong>INT8</strong><span>Optimized inference</span></div>
          </div>
        </section>

        <section className="workspace" id="workspace">
          <div className="section-heading"><div><span className="section-kicker">LIVE CLASSIFIER</span><h2>Intent playground</h2></div><div className="model-chip"><span className="chip-pulse"/><BrainCircuit size={14}/> DISTILBERT · ONNX</div></div>
          <div className="work-grid">
            <div className="panel input-panel">
              <div className="panel-top"><div className="panel-label"><MessageSquareText size={16}/> CUSTOMER MESSAGE</div><span className="mono">{text.length}/500</span></div>
              <textarea value={text} maxLength={500} onChange={e => setText(e.target.value)} onKeyDown={e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) classify(); }} placeholder="Describe the customer's banking issue...&#10;&#10;Example: I made a cash withdrawal but the ATM didn't dispense any money." />
              <div className="input-bottom"><span><Command size={12}/> Enter to classify · Ctrl + Enter</span><button className="clear-btn" onClick={() => {setText("");setResult(null);setError("");}} disabled={!text}>Clear <X size={13}/></button></div>
              <div className="examples"><span>TRY AN EXAMPLE</span><div>{examples.map(item => <button key={item} onClick={() => {setText(item);setError("");}}>{item}</button>)}</div></div>
              <button className="classify-btn" onClick={() => classify()} disabled={!text.trim() || loading}>{loading ? <><LoaderCircle className="spin" size={17}/> Analyzing message...</> : <><Sparkles size={17}/> Classify intent <span>→</span></>}</button>
              {error && <div className="error-box"><CircleHelp size={16}/><span>{error}</span></div>}
              <div className="privacy-note"><ShieldCheck size={13}/> Messages are processed by the demo API. Avoid entering real account or personal information.</div>
            </div>

            <div className="panel result-panel">
              <div className="panel-top"><div className="panel-label"><Activity size={16}/> PREDICTION RESULT</div>{result && <button className="icon-btn" onClick={copyResult} title="Copy JSON"><Copy size={15}/>{copied ? "Copied" : "Copy"}</button>}</div>
              {!result && !loading && <div className="empty-result"><div className="empty-icon"><BrainCircuit size={27}/></div><h3>Waiting for input</h3><p>Your predicted banking intent and confidence scores will appear here.</p><div className="empty-decoration"><span/><span/><span/><span/><span/><span/><span/></div></div>}
              {loading && <div className="loading-result"><div className="loader-orbit"><BrainCircuit size={28}/></div><h3>Reading between the lines</h3><p>Running optimized ONNX inference...</p><div className="loading-bar"><i/></div></div>}
              {result && <div className="prediction-content">
                <div className="result-overline">MOST LIKELY INTENT <span className="success-tag"><Check size={11}/> PREDICTED</span></div>
                <h3 className="intent-name">{prettyLabel(result.label)}</h3>
                <div className="confidence-row"><span>Model confidence</span><strong>{confidence.toFixed(1)}%</strong></div>
                <div className="confidence-track"><i style={{width:`${confidence}%`}}/></div>
                <div className="result-metrics"><div><Clock3 size={14}/><span>Inference time</span><strong>{Number(result.latency_ms).toFixed(2)} ms</strong></div><div><Gauge size={14}/><span>Confidence</span><strong>{confidence.toFixed(1)}%</strong></div></div>
                <div className="top-intents-head"><span>TOP MATCHES</span><span>PROBABILITY</span></div>
                <div className="rank-list">{ranked.slice(0, showAll ? 3 : 3).map((item, i) => <div className="rank-item" key={item.label}><span className={`rank-number rank-${i+1}`}>0{i+1}</span><span className="rank-name">{prettyLabel(item.label)}</span><div className="rank-track"><i style={{width:`${Math.max(2,item.confidence*100)}%`}}/></div><strong>{(item.confidence*100).toFixed(1)}%</strong></div>)}</div>
              </div>}
              <div className="result-footer"><span><span className="footer-dot"/> LIVE MODEL ENDPOINT</span><span>Banking77 · 77 classes</span></div>
            </div>
          </div>
        </section>

        <section className="lower-grid" id="how-it-works">
          <div className="info-card"><div className="info-icon"><Layers3 size={18}/></div><div><span className="section-kicker">THE MODEL</span><h3>Built for banking language</h3><p>Fine-tuned on the Banking77 dataset to recognize 77 distinct customer-support intents.</p></div><div className="card-foot">DISTILBERT BASE UNCased <span>↗</span></div></div>
          <div className="info-card"><div className="info-icon"><Terminal size={18}/></div><div><span className="section-kicker">THE ENGINE</span><h3>Lean, fast inference</h3><p>Dynamic INT8 quantization and ONNX Runtime help reduce model size and CPU inference time.</p></div><div className="card-foot">ONNX RUNTIME · INT8 <span>↗</span></div></div>
          <div className="info-card"><div className="info-icon"><ShieldCheck size={18}/></div><div><span className="section-kicker">THE SERVICE</span><h3>API-first architecture</h3><p>FastAPI serves predictions through documented REST endpoints with health monitoring.</p></div><div className="card-foot">FASTAPI · REST <span>↗</span></div></div>
        </section>

        {history.length > 0 && <section className="history-section"><div className="section-heading"><div><span className="section-kicker">RECENT ACTIVITY</span><h2>Prediction history</h2></div><button className="clear-history" onClick={() => setHistory([])}><RotateCcw size={13}/> Clear history</button></div><div className="history-list">{history.map(item => <button className="history-row" key={item.id} onClick={() => {setText(item.text);setResult(item);}}><span className="history-icon"><History size={15}/></span><span className="history-text">{item.text}</span><span className="history-label">{prettyLabel(item.label)}</span><strong>{(item.confidence*100).toFixed(1)}%</strong></button>)}</div></section>}
      </main>
      <footer className="footer"><a className="brand footer-brand" href="#"><span className="brand-mark"><Network size={16}/></span><span>bank<span className="brand-accent">intent</span></span></a><span>Built with FastAPI · React · DistilBERT · ONNX Runtime</span><a href="https://github.com/arjunawasthi07/BankIntent" target="_blank" rel="noreferrer">View source <ArrowUpRight size={13}/></a></footer>
    </div>
  );
}

export default App;