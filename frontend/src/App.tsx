import { useState } from 'react';
import { LayoutDashboard, Database, Activity, Play, Zap, Rocket } from 'lucide-react';
import Dashboard from './components/Dashboard';
import TrainingForm from './components/TrainingForm';
import DatasetViewer from './components/DatasetViewer';
import EvaluationPanel from './components/EvaluationPanel';
import AdvancedPipeline from './components/AdvancedPipeline';

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');

  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'training', label: 'New Training Run', icon: Play },
    { id: 'advanced', label: 'Advanced Pipeline', icon: Rocket },
    { id: 'datasets', label: 'Datasets', icon: Database },
    { id: 'evaluation', label: 'Evaluation', icon: Activity },
  ];

  return (
    <div className="app-container">
      <nav className="sidebar glass-panel" style={{ borderRadius: 0, borderTop: 0, borderBottom: 0, borderLeft: 0 }}>
        <div className="brand">
          <Zap className="brand-icon" size={28} />
          <span>Nemotron Studio</span>
        </div>

        <div className="nav-links">
          {navItems.map(item => (
            <a
              key={item.id}
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <item.icon size={20} />
              {item.label}
            </a>
          ))}
        </div>

        <div style={{ marginTop: 'auto', padding: '1rem 0', borderTop: '1px solid var(--panel-border)' }}>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
            BASE MODEL
          </div>
          <div style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.7rem',
            color: 'var(--primary-color)',
            background: 'rgba(118, 185, 0, 0.08)',
            padding: '0.5rem',
            borderRadius: '6px',
            wordBreak: 'break-all',
          }}>
            Nemotron-3-Nano-30B
          </div>
          <div style={{
            fontSize: '0.7rem',
            color: 'var(--text-muted)',
            marginTop: '0.75rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.35rem',
          }}>
            <span style={{
              width: '6px', height: '6px',
              borderRadius: '50%',
              background: 'var(--success)',
              display: 'inline-block',
            }} />
            Mamba-2 + MoE · FP8
          </div>
        </div>
      </nav>

      <main className="main-content">
        {activeTab === 'dashboard' && <Dashboard />}
        {activeTab === 'training' && <TrainingForm onRunStarted={() => setActiveTab('dashboard')} />}
        {activeTab === 'advanced' && <AdvancedPipeline />}
        {activeTab === 'datasets' && <DatasetViewer />}
        {activeTab === 'evaluation' && <EvaluationPanel />}
      </main>
    </div>
  );
}

export default App;
