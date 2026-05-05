import React, { useState } from 'react';
import axios from 'axios';
import { Rocket, Target, Zap, ShieldAlert, Cpu } from 'lucide-react';

const AdvancedPipeline: React.FC = () => {
  const [isRunning, setIsRunning] = useState(false);
  const [activeMode, setActiveMode] = useState<string>('multistage');
  const [runName, setRunName] = useState('advanced_run_001');

  const handleStartJob = async (endpoint: string, payload: any) => {
    setIsRunning(true);
    try {
      await axios.post(`/api/${endpoint}`, payload);
      alert(`Successfully launched ${endpoint}! Check the Dashboard for progress.`);
    } catch (err) {
      console.error(err);
      alert('Failed to start advanced job. Check terminal logs.');
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <div style={{ maxWidth: '900px' }}>
      <h1>Advanced RL & SFT Pipeline</h1>
      <p className="subtitle">Boost model reasoning accuracy using advanced alignment algorithms.</p>

      <div style={{ display: 'flex', gap: '1rem', marginBottom: '2rem' }}>
        <button 
          className={`btn ${activeMode === 'multistage' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveMode('multistage')}
        >
          <Cpu size={16} /> Multi-Stage SFT
        </button>
        <button 
          className={`btn ${activeMode === 'dpo' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveMode('dpo')}
        >
          <Target size={16} /> DPO Alignment
        </button>
        <button 
          className={`btn ${activeMode === 'rlvr' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveMode('rlvr')}
        >
          <ShieldAlert size={16} /> RLVR (Verifiable Rewards)
        </button>
        <button 
          className={`btn ${activeMode === 'full' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveMode('full')}
        >
          <Rocket size={16} /> Full Competition Auto-Pilot
        </button>
      </div>

      <div className="glass-panel card">
        <div className="form-group" style={{ marginBottom: '1.5rem' }}>
          <label>Experiment Run Name</label>
          <input 
            type="text" 
            className="form-control" 
            value={runName} 
            onChange={(e) => setRunName(e.target.value)} 
          />
        </div>

        {activeMode === 'multistage' && (
          <div>
            <h3>Multi-Stage Fine-Tuning</h3>
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
              Progressively trains the model on formatting, then reasoning chains, and finally long-context generation.
            </p>
            <button 
              className="btn btn-primary" 
              disabled={isRunning}
              onClick={() => handleStartJob('train/multi-stage-sft', {
                run_name: runName,
                stages: ["format_following", "reasoning_chain", "long_context"],
                lora_rank: 64,
                learning_rate: 2e-4
              })}
            >
              <Zap size={16} /> Launch Multi-Stage SFT
            </button>
          </div>
        )}

        {activeMode === 'dpo' && (
          <div>
            <h3>Direct Preference Optimization (DPO)</h3>
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
              Aligns the model against human/synthetic preference pairs to suppress hallucinations.
            </p>
            <button 
              className="btn btn-primary" 
              disabled={isRunning}
              onClick={() => handleStartJob('train/dpo', {
                run_name: runName,
                num_samples: 500,
                learning_rate: 5e-5,
                beta: 0.1
              })}
            >
              <Zap size={16} /> Launch DPO Training
            </button>
          </div>
        )}

        {activeMode === 'rlvr' && (
          <div>
            <h3>RL with Verifiable Rewards (RLVR)</h3>
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
              Applies a deterministic reward function (e.g. math solvers) via PPO/GRPO to strongly enforce reasoning correctness.
            </p>
            <button 
              className="btn btn-primary" 
              disabled={isRunning}
              onClick={() => handleStartJob('train/rlvr', {
                run_name: runName,
                num_samples: 1000,
                learning_rate: 1e-5
              })}
            >
              <Zap size={16} /> Launch RLVR Optimization
            </button>
          </div>
        )}

        {activeMode === 'full' && (
          <div>
            <h3>Full Competition Auto-Pilot</h3>
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
              Executes the entire 6-stage NVIDIA Kaggle pipeline end-to-end: Data Prep -{'>'} SFT -{'>'} DPO -{'>'} RLVR -{'>'} Eval -{'>'} Kaggle ZIP.
            </p>
            <button 
              className="btn btn-primary" 
              disabled={isRunning}
              onClick={() => handleStartJob('pipeline/run', {
                experiment_name: runName,
                lora_rank: 64,
                learning_rate: 2e-4
              })}
            >
              <Rocket size={16} /> Engage Full Pipeline
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export default AdvancedPipeline;
