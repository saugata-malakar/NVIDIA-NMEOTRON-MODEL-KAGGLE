import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { Database, Search } from 'lucide-react';

interface DataSample {
  id: string;
  prompt: string;
  answer: string;
}

interface DatasetMeta {
  name: string;
  total_rows: number;
  columns: string[];
  sample_rows: DataSample[];
}

const DatasetViewer: React.FC = () => {
  const [activeDataset, setActiveDataset] = useState<'train' | 'test'>('train');
  const [data, setData] = useState<DatasetMeta | null>(null);
  const [loading, setLoading] = useState(true);
  const [expandedRow, setExpandedRow] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    axios.get(`/api/datasets/${activeDataset}`)
      .then(res => setData(res.data))
      .catch(err => console.error(err))
      .finally(() => setLoading(false));
  }, [activeDataset]);

  const getTaskType = (prompt: string): string => {
    if (prompt.includes('bit manipulation')) return '🔢 Bit Manipulation';
    if (prompt.includes('encryption rules')) return '🔐 Encryption';
    if (prompt.includes('numeral system')) return '🏛️ Numeral Conversion';
    if (prompt.includes('unit conversion')) return '📏 Unit Conversion';
    if (prompt.includes('gravitational constant')) return '🌍 Gravity';
    if (prompt.includes('transformation rules')) return '⚡ Equation Transform';
    return '❓ Unknown';
  };

  return (
    <div>
      <h1>Dataset Explorer</h1>
      <p className="subtitle">Inspect training and test data for the reasoning benchmark.</p>

      <div style={{ display: 'flex', gap: '1rem', marginBottom: '2rem' }}>
        <button
          className={`btn ${activeDataset === 'train' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveDataset('train')}
        >
          <Database size={16} />
          Training Set
        </button>
        <button
          className={`btn ${activeDataset === 'test' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setActiveDataset('test')}
        >
          <Search size={16} />
          Test Set
        </button>
      </div>

      {data && (
        <div className="dashboard-grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
          <div className="glass-panel card">
            <div style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Total Rows</div>
            <div className="stat-value" style={{ fontSize: '2rem' }}>{data.total_rows.toLocaleString()}</div>
          </div>
          <div className="glass-panel card">
            <div style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Columns</div>
            <div className="stat-value" style={{ fontSize: '1.25rem', color: 'var(--text-main)' }}>
              {data.columns.join(', ')}
            </div>
          </div>
          <div className="glass-panel card">
            <div style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>Dataset</div>
            <div className="stat-value" style={{ fontSize: '1.5rem', color: 'var(--secondary-color)' }}>
              {data.name}.csv
            </div>
          </div>
        </div>
      )}

      <div className="glass-panel card" style={{ marginTop: '1.5rem' }}>
        <h2>Sample Data</h2>
        {loading ? (
          <p style={{ color: 'var(--text-muted)', padding: '2rem', textAlign: 'center' }}>
            Loading...
          </p>
        ) : data?.sample_rows.map(row => (
          <div
            key={row.id}
            style={{
              borderBottom: '1px solid var(--panel-border)',
              padding: '1.25rem 0',
              cursor: 'pointer',
            }}
            onClick={() => setExpandedRow(expandedRow === row.id ? null : row.id)}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
                <code style={{ 
                  fontFamily: 'var(--font-mono)', 
                  color: 'var(--primary-color)',
                  fontSize: '0.85rem',
                  background: 'rgba(118, 185, 0, 0.1)',
                  padding: '0.25rem 0.5rem',
                  borderRadius: '4px',
                }}>
                  {row.id}
                </code>
                <span style={{ 
                  fontSize: '0.8rem',
                  padding: '0.2rem 0.6rem',
                  borderRadius: '9999px',
                  background: 'rgba(59, 130, 246, 0.15)',
                  color: '#60a5fa',
                }}>
                  {getTaskType(row.prompt)}
                </span>
              </div>
              {row.answer && (
                <code style={{ 
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--success)',
                  fontSize: '0.85rem',
                }}>
                  Answer: {row.answer.substring(0, 30)}{row.answer.length > 30 ? '...' : ''}
                </code>
              )}
            </div>

            {expandedRow === row.id && (
              <div style={{
                marginTop: '1rem',
                padding: '1rem',
                background: 'rgba(0, 0, 0, 0.3)',
                borderRadius: '8px',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.85rem',
                lineHeight: '1.6',
                whiteSpace: 'pre-wrap',
                color: 'var(--text-muted)',
              }}>
                {row.prompt}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};

export default DatasetViewer;
