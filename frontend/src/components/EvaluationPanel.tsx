import React, { useState } from 'react';
import axios from 'axios';
import { Play, CheckCircle2, XCircle, Package } from 'lucide-react';

const EvaluationPanel: React.FC = () => {
  const [adapterPath, setAdapterPath] = useState('');
  const [dataset, setDataset] = useState<'train' | 'test'>('train');
  const [maxSamples, setMaxSamples] = useState(100);
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<any>(null);

  const [adapters, setAdapters] = useState<any[]>([]);

  React.useEffect(() => {
    axios.get('/api/adapters')
      .then(res => setAdapters(res.data))
      .catch(() => {});
  }, []);

  const handleEvaluate = async () => {
    if (!adapterPath) return;
    setIsRunning(true);
    setResult(null);
    try {
      const res = await axios.post('/api/evaluate', {
        adapter_path: adapterPath,
        dataset,
        max_samples: maxSamples,
      });
      setResult(res.data);
      // Poll for result
      const pollInterval = setInterval(async () => {
        const jobRes = await axios.get(`/api/jobs/${res.data.job_id}`);
        if (jobRes.data.status === 'completed' || jobRes.data.status === 'failed') {
          setResult(jobRes.data);
          setIsRunning(false);
          clearInterval(pollInterval);
        }
      }, 5000);
    } catch (err) {
      console.error(err);
      setIsRunning(false);
    }
  };

  const handleCreateSubmission = async () => {
    if (!adapterPath) return;
    try {
      const res = await axios.post(`/api/submission/create?adapter_dir=${encodeURIComponent(adapterPath)}`);
      alert(`Submission created: ${res.data.zip_path}`);
    } catch (err: any) {
      alert(`Error: ${err.response?.data?.detail || err.message}`);
    }
  };

  return (
    <div>
      <h1>Evaluation & Submission</h1>
      <p className="subtitle">Test LoRA adapters against the reasoning benchmark and package for Kaggle.</p>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
        {/* Evaluation Form */}
        <div className="glass-panel card">
          <h2>Run Evaluation</h2>

          <div className="form-group">
            <label>LoRA Adapter</label>
            {adapters.length > 0 ? (
              <select
                className="form-control"
                value={adapterPath}
                onChange={e => setAdapterPath(e.target.value)}
              >
                <option value="">Select an adapter...</option>
                {adapters.map(a => (
                  <option key={a.path} value={a.path}>
                    {a.name} (rank={a.rank})
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                className="form-control"
                placeholder="Path to adapter directory"
                value={adapterPath}
                onChange={e => setAdapterPath(e.target.value)}
              />
            )}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            <div className="form-group">
              <label>Dataset</label>
              <select
                className="form-control"
                value={dataset}
                onChange={e => setDataset(e.target.value as 'train' | 'test')}
              >
                <option value="train">Training Set</option>
                <option value="test">Test Set</option>
              </select>
            </div>
            <div className="form-group">
              <label>Max Samples</label>
              <input
                type="number"
                className="form-control"
                value={maxSamples}
                onChange={e => setMaxSamples(Number(e.target.value))}
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: '1rem', marginTop: '1.5rem' }}>
            <button
              className="btn btn-primary"
              onClick={handleEvaluate}
              disabled={isRunning || !adapterPath}
            >
              <Play size={16} />
              {isRunning ? 'Evaluating...' : 'Run Evaluation'}
            </button>
            <button
              className="btn btn-secondary"
              onClick={handleCreateSubmission}
              disabled={!adapterPath}
            >
              <Package size={16} />
              Package Submission
            </button>
          </div>
        </div>

        {/* Results */}
        <div className="glass-panel card">
          <h2>Results</h2>
          {result ? (
            <div>
              <div style={{ 
                textAlign: 'center', 
                padding: '2rem',
                borderBottom: '1px solid var(--panel-border)',
                marginBottom: '1rem',
              }}>
                <div style={{ color: 'var(--text-muted)', marginBottom: '0.5rem' }}>Accuracy</div>
                <div style={{
                  fontSize: '3rem',
                  fontWeight: 700,
                  fontFamily: 'var(--font-mono)',
                  color: (result.metrics?.accuracy || 0) > 0.5 ? 'var(--success)' : 'var(--primary-color)',
                }}>
                  {result.metrics?.accuracy
                    ? `${(result.metrics.accuracy * 100).toFixed(2)}%`
                    : result.status === 'pending' || result.status === 'running'
                      ? '...'
                      : 'N/A'
                  }
                </div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-around' }}>
                <div style={{ textAlign: 'center' }}>
                  <CheckCircle2 size={24} color="var(--success)" />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '1.5rem', marginTop: '0.5rem' }}>
                    {result.metrics?.correct || '—'}
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>Correct</div>
                </div>
                <div style={{ textAlign: 'center' }}>
                  <XCircle size={24} color="var(--danger)" />
                  <div style={{ fontFamily: 'var(--font-mono)', fontSize: '1.5rem', marginTop: '0.5rem' }}>
                    {result.metrics?.total
                      ? result.metrics.total - (result.metrics.correct || 0)
                      : '—'
                    }
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>Incorrect</div>
                </div>
              </div>

              {result.status && (
                <div style={{ textAlign: 'center', marginTop: '1.5rem' }}>
                  <span className={`badge ${result.status}`}>{result.status}</span>
                </div>
              )}

              {result.error && (
                <div style={{
                  marginTop: '1rem',
                  padding: '1rem',
                  background: 'rgba(239, 68, 68, 0.1)',
                  borderRadius: '8px',
                  border: '1px solid rgba(239, 68, 68, 0.3)',
                  color: '#f87171',
                  fontSize: '0.85rem',
                  fontFamily: 'var(--font-mono)',
                }}>
                  {result.error}
                </div>
              )}
            </div>
          ) : (
            <div style={{ 
              textAlign: 'center', 
              padding: '3rem',
              color: 'var(--text-muted)',
            }}>
              <Play size={48} style={{ opacity: 0.3, marginBottom: '1rem' }} />
              <p>Run an evaluation to see results here.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default EvaluationPanel;
