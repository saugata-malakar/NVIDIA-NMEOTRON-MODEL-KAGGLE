import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { RefreshCw, Activity, Cpu, Layers } from 'lucide-react';

interface Job {
  job_id: string;
  run_name: string;
  status: string;
  created_at: string;
  metrics?: Record<string, any>;
}

const Dashboard: React.FC = () => {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchJobs = async () => {
    try {
      setLoading(true);
      const res = await axios.get('/api/jobs');
      setJobs(res.data);
    } catch (err) {
      console.error("Failed to fetch jobs", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchJobs();
    const interval = setInterval(fetchJobs, 10000); // Poll every 10s
    return () => clearInterval(interval);
  }, []);

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h1>Active Dashboard</h1>
          <p className="subtitle">Monitor Nemotron-3-Nano-30B LoRA fine-tuning runs.</p>
        </div>
        <button className="btn btn-secondary" onClick={fetchJobs}>
          <RefreshCw size={16} className={loading ? 'spinning' : ''} />
          Refresh
        </button>
      </div>

      <div className="dashboard-grid">
        <div className="glass-panel card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-muted)' }}>
            <Activity size={20} />
            Total Runs
          </div>
          <div className="stat-value">{jobs.length}</div>
        </div>
        
        <div className="glass-panel card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-muted)' }}>
            <Cpu size={20} />
            Compute Engine
          </div>
          <div className="stat-value" style={{ fontSize: '1.5rem', color: 'var(--text-main)' }}>Blackwell G4</div>
        </div>

        <div className="glass-panel card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-muted)' }}>
            <Layers size={20} />
            Base Architecture
          </div>
          <div className="stat-value" style={{ fontSize: '1.25rem', color: 'var(--text-main)' }}>Mamba-2 + MoE (FP8)</div>
        </div>
      </div>

      <div className="glass-panel card">
        <h2>Job History</h2>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Run Name</th>
                <th>Status</th>
                <th>Created At</th>
                <th>Results</th>
              </tr>
            </thead>
            <tbody>
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={4} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2rem' }}>
                    No training runs found.
                  </td>
                </tr>
              ) : (
                jobs.map(job => (
                  <tr key={job.job_id}>
                    <td style={{ fontWeight: 500 }}>{job.run_name}</td>
                    <td>
                      <span className={`badge ${job.status}`}>
                        {job.status}
                      </span>
                    </td>
                    <td style={{ color: 'var(--text-muted)' }}>
                      {new Date(job.created_at).toLocaleString()}
                    </td>
                    <td>
                      {job.metrics?.accuracy ? `${(job.metrics.accuracy * 100).toFixed(2)}%` : '-'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
      <style>{`
        .spinning { animation: spin 1s linear infinite; }
        @keyframes spin { 100% { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
};

export default Dashboard;
