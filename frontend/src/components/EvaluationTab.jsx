import React, { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

export default function EvaluationTab({ metrics }) {
  const [modeFilter, setModeFilter] = useState('all')

  if (!metrics) {
    return <div className="card">Loading optimization and evaluation metrics from FastAPI `/metrics`...</div>
  }

  const trials = (metrics.optimization_trials || []).filter(
    (t) => modeFilter === 'all' || t.mode === modeFilter
  )
  const testRows = metrics.test_metrics || []

  return (
    <div>
      <h2 className="section-heading">Model Optimization Experiments &amp; Held-Out Test Evaluation</h2>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
          <h3 className="section-heading" style={{ margin: 0 }}>
            Validation Optimization Search ({trials.length} Trials)
          </h3>
          <select value={modeFilter} onChange={(e) => setModeFilter(e.target.value)} style={{ padding: '6px 10px', borderRadius: 6 }}>
            <option value="all">All Regimes (14 Trials)</option>
            <option value="early">Early-Intervention ANN</option>
            <option value="trajectory">Mid-Year Trajectory LSTM</option>
          </select>
        </div>

        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={trials} layout="vertical" margin={{ left: 160, right: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis type="number" />
            <YAxis type="category" dataKey="trial_id" width={190} tick={{ fontSize: 11 }} />
            <Tooltip />
            <Bar dataKey="val_rmse" name="Validation RMSE (Lower = Better)" fill="#1d4ed8" radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>

        <div className="table-wrap" style={{ marginTop: 14 }}>
          <table>
            <thead>
              <tr>
                <th>Trial ID</th>
                <th>Architecture</th>
                <th>Mode</th>
                <th>Sens.</th>
                <th>Act.</th>
                <th>Opt.</th>
                <th>LR</th>
                <th>WD</th>
                <th>Dropout</th>
                <th>Hidden</th>
                <th>Best Ep</th>
                <th>Val Loss</th>
                <th>Val RMSE</th>
                <th>Val AUC</th>
                <th>Val F1</th>
              </tr>
            </thead>
            <tbody>
              {trials.map((t) => {
                const isWinner =
                  t.trial_id === 'early_silu_adamw_reg' ||
                  t.trial_id === 'traj_silu_adamw_deep' ||
                  t.trial_id === 'early_fair_no_sensitive'
                return (
                  <tr key={t.trial_id} className={isWinner ? 'highlight-row' : ''}>
                    <td><code>{t.trial_id}</code></td>
                    <td>{t.model_family}</td>
                    <td>{t.mode}</td>
                    <td>{String(t.include_sensitive)}</td>
                    <td>{t.activation}</td>
                    <td>{t.optimizer_name}</td>
                    <td>{t.lr}</td>
                    <td>{t.weight_decay}</td>
                    <td>{t.dropout}</td>
                    <td>{t.hidden_dim}</td>
                    <td>{t.best_epoch}</td>
                    <td>{Number(t.best_val_loss).toFixed(4)}</td>
                    <td>{Number(t.val_rmse).toFixed(4)}</td>
                    <td>{Number(t.val_roc_auc).toFixed(4)}</td>
                    <td>{Number(t.val_f1).toFixed(4)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <h3 className="section-heading">
          Held-Out Test Benchmark (166 Unseen Enrollments / 100 Unseen Students)
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Mode</th>
                <th>MAE ↓</th>
                <th>RMSE ↓</th>
                <th>R² ↑</th>
                <th>Accuracy ↑</th>
                <th>Precision ↑</th>
                <th>Recall ↑</th>
                <th>F1 ↑</th>
                <th>ROC-AUC ↑</th>
                <th>PR-AUC ↑</th>
                <th>Brier ↓</th>
                <th>TN / FP / FN / TP</th>
              </tr>
            </thead>
            <tbody>
              {testRows.map((row) => (
                <tr
                  key={row.model_name}
                  className={row.model_name.includes('PyTorch') ? 'highlight-row' : ''}
                >
                  <td>{row.model_name}</td>
                  <td><code>{row.mode}</code></td>
                  <td>{Number(row.mae).toFixed(4)}</td>
                  <td>{Number(row.rmse).toFixed(4)}</td>
                  <td>{Number(row.r2).toFixed(4)}</td>
                  <td>{Number(row.accuracy).toFixed(4)}</td>
                  <td>{Number(row.precision).toFixed(4)}</td>
                  <td>{Number(row.recall).toFixed(4)}</td>
                  <td>{Number(row.f1).toFixed(4)}</td>
                  <td>{Number(row.roc_auc).toFixed(4)}</td>
                  <td>{Number(row.pr_auc).toFixed(4)}</td>
                  <td>{Number(row.brier_score).toFixed(4)}</td>
                  <td>{`${row.tn} / ${row.fp} / ${row.fn} / ${row.tp}`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-3">
        <div className="card">
          <h4 style={{ marginTop: 0 }}>Optimization Comparison</h4>
          <img className="figure-img" src="/artifacts/figures/fig3_optimization_comparison.png" alt="Optimization Comparison" />
        </div>
        <div className="card">
          <h4 style={{ marginTop: 0 }}>Training Convergence Curves</h4>
          <img className="figure-img" src="/artifacts/figures/fig4_training_curves.png" alt="Training Curves" />
        </div>
        <div className="card">
          <h4 style={{ marginTop: 0 }}>Held-Out ROC, PR &amp; Residuals</h4>
          <img className="figure-img" src="/artifacts/figures/fig5_test_evaluation.png" alt="Held-out Evaluation" />
        </div>
      </div>
    </div>
  )
}
