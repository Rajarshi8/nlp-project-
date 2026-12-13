import React, { useState } from 'react'

export default function FairnessTab({ fairness }) {
  const [modelFilter, setModelFilter] = useState('ALL')

  if (!fairness) {
    return <div className="card">Loading fairness audit data from FastAPI `/fairness`...</div>
  }

  const dispRows = fairness.disparity_summary || []
  const subRows = (fairness.subgroup_metrics || []).filter(
    (r) => modelFilter === 'ALL' || r.model === modelFilter
  )

  return (
    <div>
      <h2 className="section-heading">Fairness Audit, Sensitive-Attribute Ablation &amp; Limitations</h2>

      <div className="callout callout-info">
        <strong>Key Fairness Finding (Proxy Amplification under Unawareness):</strong> Removing explicit sensitive
        attributes (<code>sex</code>, <code>age</code>, <code>address</code>, <code>famsize</code>, <code>Pstatus</code>) in{' '}
        <code>EarlyInterventionANN-Fair</code> reduces <code>parent_edu_tier</code> MAE gap (<code>0.1008 → 0.0033</code>)
        and <code>subject</code> equal-opportunity gap (<code>0.1190 → 0.0536</code>), yet <strong>amplifies</strong>{' '}
        <code>address</code> and <code>parent_edu_tier</code> classification disparities because correlated proxies
        (<code>traveltime</code>, <code>internet</code>, <code>Medu</code>/<code>Fedu</code>) remain. By contrast,{' '}
        <code>AcademicTrajectoryLSTM</code> keeps false-positive rate gaps at <strong>&le; 0.0245</strong> across all four attributes.
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <h3 className="section-heading">Disparity Summary on Held-Out Test Set (Lower = More Equitable)</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Attribute</th>
                <th>Demographic Parity Diff ↓</th>
                <th>Equal Opportunity Diff ↓</th>
                <th>FPR Gap ↓</th>
                <th>MAE Gap ↓</th>
              </tr>
            </thead>
            <tbody>
              {dispRows.map((r, idx) => (
                <tr key={`${r.model}-${r.attribute}-${idx}`} className={r.model === 'AcademicTrajectoryLSTM' ? 'highlight-row' : ''}>
                  <td>{r.model}</td>
                  <td><code>{r.attribute}</code></td>
                  <td>{Number(r.demographic_parity_diff).toFixed(4)}</td>
                  <td>{Number(r.equal_opportunity_diff).toFixed(4)}</td>
                  <td>{Number(r.fpr_gap).toFixed(4)}</td>
                  <td>{Number(r.mae_gap).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <h3 className="section-heading" style={{ margin: 0 }}>Subgroup Breakdown</h3>
            <select value={modelFilter} onChange={(e) => setModelFilter(e.target.value)} style={{ padding: '6px 10px', borderRadius: 6 }}>
              <option value="ALL">All 3 Models</option>
              <option value="EarlyInterventionANN">EarlyInterventionANN</option>
              <option value="EarlyInterventionANN (Fair)">EarlyInterventionANN (Fair)</option>
              <option value="AcademicTrajectoryLSTM">AcademicTrajectoryLSTM</option>
            </select>
          </div>
          <div className="table-wrap" style={{ maxHeight: 380 }}>
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Attribute</th>
                  <th>Subgroup</th>
                  <th>n</th>
                  <th>Actual Risk</th>
                  <th>Pred Risk</th>
                  <th>MAE</th>
                  <th>TPR</th>
                  <th>FPR</th>
                  <th>F1</th>
                </tr>
              </thead>
              <tbody>
                {subRows.map((r, idx) => (
                  <tr key={`${r.model}-${r.attribute}-${r.subgroup}-${idx}`}>
                    <td>{r.model}</td>
                    <td><code>{r.attribute}</code></td>
                    <td>{r.subgroup}</td>
                    <td>{r.n}</td>
                    <td>{Number(r.actual_at_risk_rate).toFixed(4)}</td>
                    <td>{Number(r.predicted_at_risk_rate).toFixed(4)}</td>
                    <td>{Number(r.mae).toFixed(4)}</td>
                    <td>{r.tpr_recall !== null ? Number(r.tpr_recall).toFixed(4) : '—'}</td>
                    <td>{r.fpr !== null ? Number(r.fpr).toFixed(4) : '—'}</td>
                    <td>{Number(r.f1).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="section-heading">Subgroup MAE &amp; Flag Rate Comparison</h3>
          <img className="figure-img" src="/artifacts/figures/fig6_fairness_audit.png" alt="Fairness Subgroup Comparison" />
        </div>
      </div>

      <div className="callout callout-warn" style={{ marginBottom: 0 }}>
        <strong>Ethical Safeguards &amp; System Limitations:</strong>
        <ul style={{ margin: '8px 0 0', paddingLeft: 20 }}>
          <li><strong>Historical &amp; Geographic Scope:</strong> Collected from two Portuguese public schools (2005–2006, n=1,044); requires local recalibration before external deployment.</li>
          <li><strong>Small-N Subgroup Variance:</strong> Rural test subgroup (<code>address=R</code>) has <code>n=34</code> (11 positives), widening confidence intervals on rural TPR.</li>
          <li><strong>Zero-Inflated G3=0 Cliff:</strong> 53 enrollments terminate at <code>G3=0</code> despite positive G1/G2 grades, creating regression outliers.</li>
          <li><strong>Supportive Advising Only:</strong> Predictions must trigger tutoring, attendance outreach, and advisor support—never punitive tracking or automated exclusion.</li>
        </ul>
      </div>
    </div>
  )
}
