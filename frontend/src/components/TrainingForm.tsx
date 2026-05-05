import React, { useState } from 'react';
import axios from 'axios';
import { Play } from 'lucide-react';

interface TrainingFormProps {
  onRunStarted: () => void;
}

const TrainingForm: React.FC<TrainingFormProps> = ({ onRunStarted }) => {
  const [formData, setFormData] = useState({
    run_name: 'exp_nemotron_001',
    lora_rank: 32,
    lora_alpha: 32,
    learning_rate: 0.0001,
    num_epochs: 3,
    batch_size: 4
  });

  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const { name, value, type } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: type === 'number' ? Number(value) : value
    }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSubmitting(true);
    try {
      await axios.post('/api/train', formData);
      onRunStarted();
    } catch (err) {
      console.error(err);
      alert('Failed to start training run.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div style={{ maxWidth: '800px' }}>
      <h1>Configure LoRA Training</h1>
      <p className="subtitle">Launch a fine-tuning job on Nemotron-3-Nano-30B for the reasoning benchmark.</p>

      <form onSubmit={handleSubmit} className="glass-panel card">
        <div className="form-group">
          <label>Run Name</label>
          <input 
            type="text" 
            name="run_name" 
            className="form-control" 
            value={formData.run_name} 
            onChange={handleChange} 
            required 
          />
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
          <div className="form-group">
            <label>LoRA Rank (Max 32)</label>
            <input 
              type="number" 
              name="lora_rank" 
              className="form-control" 
              value={formData.lora_rank} 
              onChange={handleChange} 
              min={1} 
              max={32} 
            />
          </div>
          <div className="form-group">
            <label>LoRA Alpha</label>
            <input 
              type="number" 
              name="lora_alpha" 
              className="form-control" 
              value={formData.lora_alpha} 
              onChange={handleChange} 
            />
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '1rem' }}>
          <div className="form-group">
            <label>Learning Rate</label>
            <input 
              type="number" 
              name="learning_rate" 
              className="form-control" 
              value={formData.learning_rate} 
              onChange={handleChange} 
              step="0.00001" 
            />
          </div>
          <div className="form-group">
            <label>Epochs</label>
            <input 
              type="number" 
              name="num_epochs" 
              className="form-control" 
              value={formData.num_epochs} 
              onChange={handleChange} 
            />
          </div>
          <div className="form-group">
            <label>Batch Size</label>
            <input 
              type="number" 
              name="batch_size" 
              className="form-control" 
              value={formData.batch_size} 
              onChange={handleChange} 
            />
          </div>
        </div>

        <div style={{ marginTop: '2rem', display: 'flex', justifyContent: 'flex-end' }}>
          <button type="submit" className="btn btn-primary" disabled={isSubmitting}>
            <Play size={18} />
            {isSubmitting ? 'Starting...' : 'Launch Training'}
          </button>
        </div>
      </form>
    </div>
  );
};

export default TrainingForm;
